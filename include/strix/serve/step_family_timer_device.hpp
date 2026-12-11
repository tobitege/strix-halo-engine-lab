#pragma once

// Device half of STRIX_STEP_FAMILY_TIMER (contract in strix/serve/step_family_timer.hpp): one single-thread stamp kernel
// per family boundary, captured into graphs as an ordinary kernel node, so it times graph replays on CUDA and HIP alike.
// Host TUs get the no-op step_family of the neutral header.

#include "strix/serve/step_family_timer.hpp"

#if STRIX_FAMILY_DEVICE

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_FAMILY_RT(name) hip##name
#else
#include <cuda_runtime.h>
#define STRIX_FAMILY_RT(name) cuda##name
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace strix::serve {
namespace family_detail {

template <int = 0>
__global__ void step_family_stamp(unsigned long long* words, unsigned family, unsigned launch_family,
                                  unsigned long long launches, unsigned round) {
#if defined(__HIPCC__)
    const auto now = static_cast<std::uint64_t>(wall_clock64());
#else
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
    const auto previous = atomicExch(words, static_cast<unsigned long long>(step_family_pack(now, family)));
    const auto closed = step_family_close(previous, now);
    if (closed.family < kStepFamilies) atomicAdd(words + kFamilyTicksAt + closed.family, static_cast<unsigned long long>(closed.ticks));
    if (launches != 0ULL && launch_family < kStepFamilies) atomicAdd(words + kFamilyLaunchesAt + launch_family, launches);
    if (family < kStepFamilies) atomicAdd(words + kFamilyStampsAt + family, 1ULL);
    if (round != 0U) atomicAdd(words + kFamilyRoundsAt, 1ULL);
}

using Stream = STRIX_FAMILY_RT(Stream_t);
using Graph = STRIX_FAMILY_RT(Graph_t);

// One per process (inline function static: shared by every device TU of the binary). The totals live on the device
// current at the first allocation; a stamp issued while another device is current (TP2 ranks, replicated cohorts) is
// skipped and counted, never launched with a foreign pointer. Host state is atomic or under mutex_ (serving threads).
class StepFamilyClock {
public:
    static StepFamilyClock& get() noexcept {
        static StepFamilyClock clock;
        return clock;
    }

    void stamp(StepFamily family, Stream stream, bool round = false) noexcept {
        STRIX_FAMILY_RT(StreamCaptureStatus) status = STRIX_FAMILY_RT(StreamCaptureStatusNone);
        Graph graph{};
#if defined(__HIPCC__)
        const auto query = hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr);
#elif CUDART_VERSION >= 13000
        const auto query = cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr);
#else
        const auto query = cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr);
#endif
        if (query != STRIX_FAMILY_RT(Success)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            skip();
            return;
        }
        auto& thread = thread_state();
        const bool capturing = status == STRIX_FAMILY_RT(StreamCaptureStatusActive);
        if (status != STRIX_FAMILY_RT(StreamCaptureStatusNone) && !capturing) {  // invalidated capture
            skip();
            return;
        }
        if (!(capturing ? words_.load(std::memory_order_acquire) != nullptr : ensure())) {  // no allocation in a capture
            skip();
            return;
        }
        int current = -1;
        if (STRIX_FAMILY_RT(GetDevice)(&current) != STRIX_FAMILY_RT(Success) ||
            current != device_.load(std::memory_order_acquire)) {  // totals belong to another device
            (void)STRIX_FAMILY_RT(GetLastError)();
            skip();
            return;
        }
        auto* const words = words_.load(std::memory_order_acquire);
        unsigned long long launches = 0ULL;
        unsigned launch_family = static_cast<unsigned>(thread.family);
        std::size_t nodes = 0U;
        if (capturing) {
            if (STRIX_FAMILY_RT(GraphGetNodes)(graph, nullptr, &nodes) == STRIX_FAMILY_RT(Success)) {
                // A new capture: its nodes before the first stamp belong to the thread's family at that point.
                const std::size_t base = graph == thread.graph ? thread.nodes : 0U;
                launches = nodes >= base ? nodes - base : 0U;
            } else {
                (void)STRIX_FAMILY_RT(GetLastError)();
            }
        }
        step_family_stamp<<<1, 1, 0, stream>>>(words, static_cast<unsigned>(family), launch_family, launches,
                                                round ? 1U : 0U);
        if (STRIX_FAMILY_RT(GetLastError)() != STRIX_FAMILY_RT(Success)) {
            skip();
            return;
        }
        thread.graph = capturing ? graph : Graph{};
        thread.nodes = capturing ? nodes + 1U : 0U;  // the stamp node itself is not a launch of the family
        thread.family = family;
        {
            std::lock_guard lock(mutex_);
            last_stream_ = stream;  // a captured stream is the one its graph replays on
            has_last_ = true;
        }
        std::call_once(bind_once_, [this] { bind_hooks(); });
    }

    [[nodiscard]] static StepFamily thread_family() noexcept { return thread_state().family; }

    // Allocates the device totals (outside any capture: record_step_graph calls it before it begins one).
    bool ensure() noexcept {
        if (words_.load(std::memory_order_acquire)) return true;
        if (failed_.load(std::memory_order_acquire)) return false;
        std::lock_guard lock(mutex_);
        if (words_.load(std::memory_order_acquire)) return true;
        if (failed_.load(std::memory_order_relaxed)) return false;
        return allocate();
    }

private:
    struct ThreadState {
        Graph graph{};
        std::size_t nodes = 0U;
        StepFamily family = StepFamily::other;
    };
    static ThreadState& thread_state() noexcept {
        static thread_local ThreadState state;
        return state;
    }

    void skip() noexcept { skipped_.fetch_add(1U, std::memory_order_relaxed); }

    bool last(Stream& stream) noexcept {
        std::lock_guard lock(mutex_);
        stream = last_stream_;
        return has_last_;
    }

    // Under mutex_.
    bool allocate() noexcept {
        int device = 0;
        void* words = nullptr;
        if (STRIX_FAMILY_RT(GetDevice)(&device) != STRIX_FAMILY_RT(Success) ||
            STRIX_FAMILY_RT(Malloc)(&words, kFamilyStateWords * sizeof(std::uint64_t)) != STRIX_FAMILY_RT(Success) ||
            STRIX_FAMILY_RT(Memset)(words, 0, kFamilyStateWords * sizeof(std::uint64_t)) != STRIX_FAMILY_RT(Success) ||
            STRIX_FAMILY_RT(DeviceSynchronize)() != STRIX_FAMILY_RT(Success)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            failed_.store(true, std::memory_order_release);
            return false;
        }
#if defined(__HIPCC__)
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess && khz > 0)
            ticks_per_ms_ = static_cast<double>(khz);
        else
            (void)hipGetLastError();
#else
        ticks_per_ms_ = 1.0e6;  // %globaltimer counts ns
#endif
        device_.store(device, std::memory_order_release);
        words_.store(static_cast<unsigned long long*>(words), std::memory_order_release);  // publishes ticks_per_ms_
        return true;
    }

    void bind_hooks() noexcept {
        auto& hooks = step_family_hooks();
        hooks.context = this;
        hooks.round_begin = [](void* self) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            Stream stream{};
            if (clock->last(stream)) clock->stamp(StepFamily::setup, stream);
        };
        hooks.round_end = [](void* self) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            Stream stream{};
            if (clock->last(stream)) clock->stamp(StepFamily::host, stream, true);
        };
        hooks.read = [](void* self, StepFamilyTotals& totals, double& ticks_per_ms, std::uint64_t& skipped) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            std::array<std::uint64_t, kFamilyStateWords> words{};
            auto* const source = clock->words_.load(std::memory_order_acquire);
            if (!source ||
                STRIX_FAMILY_RT(Memcpy)(words.data(), source, sizeof words, STRIX_FAMILY_RT(MemcpyDeviceToHost)) !=
                    STRIX_FAMILY_RT(Success)) {
                (void)STRIX_FAMILY_RT(GetLastError)();
                return false;
            }
            totals = StepFamilyTotals::from_words(words.data());
            ticks_per_ms = clock->ticks_per_ms_;
            skipped = clock->skipped_.load(std::memory_order_relaxed);
            return true;
        };
        hooks.bound.store(true, std::memory_order_release);
    }

    std::atomic<unsigned long long*> words_{nullptr};
    std::atomic<int> device_{-1};
    std::atomic<bool> failed_{false};
    std::atomic<std::uint64_t> skipped_{0U};
    double ticks_per_ms_ = 1.0e6;  // written before words_ is published
    bool has_last_ = false;        // guarded by mutex_
    Stream last_stream_{};         // guarded by mutex_
    std::once_flag bind_once_;
    std::mutex mutex_;
};

}  // namespace family_detail

// A family boundary on `stream` (any type convertible to the native stream; others are ignored). Off: one load.
template <class S>
inline void step_family(StepFamily family, S stream) noexcept {
    if (step_family_timer_level() == 0U) return;
    if constexpr (std::is_convertible_v<S, family_detail::Stream>)
        family_detail::StepFamilyClock::get().stamp(family, static_cast<family_detail::Stream>(stream));
}

// Before a capture begins: the totals exist, so the captured stamps have their address.
inline void step_family_prepare() noexcept {
    if (step_family_timer_level() != 0U) (void)family_detail::StepFamilyClock::get().ensure();
}

// Level 2: an eager copy or clear as its own family, then back to the family it interrupted. Captured copies stay in
// the enclosing family (a stamp between bound launches would change the captured edges the executor validates).
struct StepFamilyCopyScope {
    family_detail::Stream stream{};
    StepFamily resume = StepFamily::other;
    bool active = false;
    explicit StepFamilyCopyScope(family_detail::Stream s) noexcept : stream(s) {
        if (step_family_timer_level() < 2U) return;
        STRIX_FAMILY_RT(StreamCaptureStatus) status = STRIX_FAMILY_RT(StreamCaptureStatusNone);
        if (STRIX_FAMILY_RT(StreamIsCapturing)(stream, &status) != STRIX_FAMILY_RT(Success) ||
            status != STRIX_FAMILY_RT(StreamCaptureStatusNone)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            return;
        }
        resume = family_detail::StepFamilyClock::thread_family();
        family_detail::StepFamilyClock::get().stamp(StepFamily::copies, stream);
        active = true;
    }
    ~StepFamilyCopyScope() {
        if (active) family_detail::StepFamilyClock::get().stamp(resume, stream);
    }
    StepFamilyCopyScope(const StepFamilyCopyScope&) = delete;
    StepFamilyCopyScope& operator=(const StepFamilyCopyScope&) = delete;
};

}  // namespace strix::serve

#undef STRIX_FAMILY_RT

#endif
