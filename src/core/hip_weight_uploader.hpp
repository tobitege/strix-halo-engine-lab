#pragma once
// HIP part of core::WeightLoadQueue: pinned staging, non-blocking copy streams, one event per ticket.
// Nothing here waits unless asked to (wait / drain), and nothing uses the legacy stream, so weight copies never
// order themselves against the engine's kernels.
#include "weight_load_queue.hpp"
#include "work_submission.hpp"
#include "strix/hip/arch.hpp"
#include "strix/pinned_host.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::core {

class HipWeightUploader final : public WeightUploader {
public:
    explicit HipWeightUploader(bool request_dual = envcfg::flag("STRIX_HIP_WEIGHT_DUAL_COPY_QUEUE", false)) {
        ok(hipGetDevice(&device_), "device");
        if (request_dual) {
            hipDeviceProp_t props{};
            ok(hipGetDeviceProperties(&props, device_), "copy capabilities");
            queues_ = resolve_weight_copy_queues(true, hip::arch::target_from_name(props.gcnArchName) ==
                hip::arch::Target::Gfx1151, props.asyncEngineCount);
            std::fprintf(stderr, "weight copy queue requested=dual effective=%s arch=%s async_engines=%d\n",
                         queues_ == WeightCopyQueues::dual ? "dual" : "single", props.gcnArchName, props.asyncEngineCount);
        }
        ok(hipStreamCreateWithFlags(&streams_[0], hipStreamNonBlocking), "copy stream");
        if (queues_ == WeightCopyQueues::dual) {
            const auto err = hipStreamCreateWithFlags(&streams_[1], hipStreamNonBlocking);
            if (err != hipSuccess) {
                (void)hipStreamDestroy(streams_[0]);
                ok(err, "second copy stream");
            }
        }
    }
    ~HipWeightUploader() override {
        for (auto stream : streams_) if (stream != nullptr) (void)hipStreamSynchronize(stream);
        for (auto& [token, live] : live_) (void)hipEventDestroy(live.event);
        for (auto event : spare_) (void)hipEventDestroy(event);
        for (auto stream : streams_) if (stream != nullptr) (void)hipStreamDestroy(stream);
    }
    HipWeightUploader(const HipWeightUploader&) = delete;
    HipWeightUploader& operator=(const HipWeightUploader&) = delete;
    // The incumbent copy stream. A dual-queue consumer waits on its ticket.
    [[nodiscard]] hipStream_t stream() const { return streams_[0]; }
    [[nodiscard]] WeightCopyQueues queues() const { return queues_; }

    std::uint8_t* allocate(std::uint64_t bytes) override {
        bind();
        void* p = nullptr;
        // Shared host allocator (STRIX_HOST_ANON_PIN): staging pages out of compaction / reclaim while the load's
        // device allocations drive both (rank load under a full page cache: hundreds of queue evictions).
        // allocate_io: staging is the target of the load's O_DIRECT reads, at every size class.
        ok(strix::host_pin::allocate_io(&p, static_cast<std::size_t>(bytes), hipHostMallocDefault), "pinned staging");
        std::lock_guard<std::mutex> lock(m_);
        pinned_ += bytes;
        peak_pinned_ = std::max(peak_pinned_, pinned_);
        return static_cast<std::uint8_t*>(p);
    }
    void release(std::uint8_t* staging, std::uint64_t bytes) noexcept override {
        (void)strix::host_pin::release(staging);
        std::lock_guard<std::mutex> lock(m_);
        pinned_ -= bytes;
    }
    Token submit(const std::uint8_t* staging, const Copy* copies, std::size_t count) override {
        bind();
        std::lock_guard<std::mutex> lock(m_);  // copies and event are adjacent on the selected stream
        const auto lane = weight_copy_lane(queues_, next_);
        const auto stream = streams_[lane];
        WeightCopyRange range;
        if (queues_ == WeightCopyQueues::dual) {
            for (std::size_t i = 0; i < count; ++i) {
                if (!range.include(reinterpret_cast<std::uintptr_t>(copies[i].device), copies[i].bytes))
                    throw std::invalid_argument("weight upload destination range overflow");
            }
        }
        // All bookkeeping memory is taken before the first copy is enqueued: once a copy references the staging,
        // nothing here can fail without the stream being quiet first (and retire() never allocates).
        spare_.reserve(spare_.size() + live_.size() + 1);
        const auto slot = live_.try_emplace(next_).first;
        hipEvent_t event = nullptr;
        if (!spare_.empty()) {
            event = spare_.back();
            spare_.pop_back();
        } else if (const hipError_t made = hipEventCreateWithFlags(&event, hipEventDisableTiming); made != hipSuccess) {
            live_.erase(slot);
            ok(made, "ready event");
        }
        hipError_t e = hipSuccess;
        if (queues_ == WeightCopyQueues::dual) {
            for (const auto& [token, prior] : live_) {
                if (token != next_ && prior.lane != lane && range.overlaps(prior.range)) {
                    e = hipStreamWaitEvent(stream, prior.event, 0);
                    if (e != hipSuccess) break;
                }
            }
        }
        for (std::size_t i = 0; i < count && e == hipSuccess; ++i)
            e = hipMemcpyAsync(copies[i].device, staging + copies[i].staging_offset, static_cast<std::size_t>(copies[i].bytes),
                               hipMemcpyHostToDevice, stream);
        if (e == hipSuccess) e = hipEventRecord(event, stream);
        if (e != hipSuccess) {
            // A copy may already reference the staging: the stream is quiet before the caller gets it back.
            (void)hipStreamSynchronize(stream);
            spare_.push_back(event);
            live_.erase(slot);
            ok(e, "weight upload");
        }
        slot->second = {event, range, lane};
        return next_++;
    }
    bool done(Token token) override {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = live_.find(token);
        if (it == live_.end()) return true;
        const hipError_t e = hipEventQuery(it->second.event);
        if (e == hipErrorNotReady) return false;
        ok(e, "ready event query");
        return true;
    }
    void wait(Token token) override {
        hipEvent_t event = nullptr;
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto it = live_.find(token);
            if (it == live_.end()) return;
            event = it->second.event;
        }
        bind();
        ok(hipEventSynchronize(event), "ready event");
    }
    void retire(Token token) noexcept override {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = live_.find(token);
        if (it == live_.end()) return;
        spare_.push_back(it->second.event);
        live_.erase(it);
    }
    void drain() override {
        bind();
        std::lock_guard<std::mutex> lock(m_);
        hipError_t status = hipSuccess;
        for (auto stream : streams_) {
            if (stream == nullptr) continue;
            const auto done = hipStreamSynchronize(stream);
            if (status == hipSuccess) status = done;
        }
        ok(status, "weight upload");
    }
    [[nodiscard]] std::uint64_t peak_pinned_bytes() const {
        std::lock_guard<std::mutex> lock(m_);
        return peak_pinned_;
    }

private:
    static void ok(hipError_t e, const char* what) {
        if (e != hipSuccess) throw std::runtime_error(std::string("weight load: ") + what + ": " + hipGetErrorString(e));
    }
    // Worker threads start on device 0: every entry point runs on the device the uploader was created on.
    void bind() const {
        thread_local int bound = -1;
        if (bound != device_) {
            ok(hipSetDevice(device_), "device");
            bound = device_;
        }
    }
    int device_ = 0;
    WeightCopyQueues queues_ = WeightCopyQueues::single;
    std::array<hipStream_t, 2> streams_{};
    struct Live {
        hipEvent_t event{};
        WeightCopyRange range{};
        unsigned lane{};
    };
    mutable std::mutex m_;
    std::unordered_map<Token, Live> live_;
    std::vector<hipEvent_t> spare_;
    Token next_ = 1;
    std::uint64_t pinned_ = 0, peak_pinned_ = 0;
};

// Content hash of device memory, read back in pieces through pageable host memory (identity gates only).
inline std::uint64_t device_weight_hash64(const void* device, std::uint64_t bytes) {
    constexpr std::uint64_t piece = std::uint64_t{64} << 20;
    std::vector<std::uint8_t> host(static_cast<std::size_t>(std::min(piece, std::max<std::uint64_t>(bytes, 1))));
    std::uint64_t h = 0;
    for (std::uint64_t at = 0; at < bytes; at += piece) {
        const std::uint64_t n = std::min(piece, bytes - at);
        if (hipMemcpy(host.data(), static_cast<const std::uint8_t*>(device) + at, static_cast<std::size_t>(n), hipMemcpyDeviceToHost) != hipSuccess)
            throw std::runtime_error("weight load: device read-back failed");
        h = weight_hash64(host.data(), n, h);
    }
    return h;
}

}  // namespace strix::core
