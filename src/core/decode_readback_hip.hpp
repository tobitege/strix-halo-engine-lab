#pragma once

#include "strix/device/runtime.hpp"
#include "strix/device/hip_completion_wait.hpp"
#include "strix/serial_request.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace strix::core {

// Storage for resident, fixed-budget decode on one HIP stream. The picking
// kernel writes directly into a slot. The next step can feed that same word
// while the host consumes the preceding window's separately fenced copy.
class HipDecodeReadback {
public:
    static constexpr std::uint32_t width = 8;

private:
    struct Reply {
        unsigned status;
        std::uint32_t ids[width];
    };

    struct Pinned {
        std::uint32_t seed;
        std::array<Reply, ResidentDecodeQueue::slots> replies;
    };

    struct FreePinned {
        void operator()(Pinned* p) const noexcept { (void)hipHostFree(p); }
    };

    struct Event {
        // Default release scope: a polled reply still takes the native wait.
        static constexpr unsigned flags = hipEventDisableTiming;
        hipEvent_t handle{};
        Event() {
            device::native::check(hipEventCreateWithFlags(&handle, flags), "allocate decode event");
        }
        ~Event() { (void)hipEventDestroy(handle); }
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;
    };

public:
    explicit HipDecodeReadback(hipStream_t stream) : stream_(stream) {
        void* address{};
        device::native::check(hipHostMalloc(&address, sizeof(Pinned), hipHostMallocDefault), "allocate pinned decode replies");
        host_.reset(std::construct_at(static_cast<Pinned*>(address)));
    }
    ~HipDecodeReadback() { drain(); }

    const std::uint32_t* seed(std::uint32_t token) {
        host_->seed = token;
        pending_ = true;
        device::native::copy(seed_.data(), &host_->seed, sizeof(token), device::native::host_to_device, stream_);
        return seed_.data();
    }

    void clear(std::uint32_t slot) {
        device::native::clear(status(slot), sizeof(unsigned), stream_);
    }
    [[nodiscard]] unsigned* status(std::uint32_t slot) { return &device_.data()[slot].status; }
    [[nodiscard]] std::uint32_t* id(std::uint32_t slot, std::uint32_t step) {
        return device_.data()[slot].ids + step;
    }
    void enqueue(std::uint32_t slot, std::uint32_t steps) {
        const auto bytes = offsetof(Reply, ids) + std::size_t{steps} * sizeof(std::uint32_t);
        device::native::copy(&host_->replies[slot], device_.data() + slot, bytes,
                             device::native::device_to_host, stream_);
        device::native::check(hipEventRecord(events_[slot].handle, stream_), "record decode reply");
        counts_[slot] = steps;
    }
    [[nodiscard]] std::span<const std::uint32_t> wait(std::uint32_t slot) {
        device::native::check(device::hip_wait_event(events_[slot].handle, device::hip_event_visibility(Event::flags)), "wait for decode reply");
        const auto count = counts_[slot];
        counts_[slot] = 0;
        pending_ = counts_[0] != 0U || counts_[1] != 0U;
        const auto& reply = host_->replies[slot];
        if (reply.status) throw std::runtime_error("resident decode picked a non-finite logits row");
        return std::span(reply.ids).first(count);
    }
    void drain() noexcept {
        if (pending_) (void)hipStreamSynchronize(stream_);
        pending_ = false;
    }

private:
    hipStream_t stream_;
    device::native::Buffer<Reply> device_{ResidentDecodeQueue::slots};
    device::native::Buffer<std::uint32_t> seed_{1U};
    std::array<Event, ResidentDecodeQueue::slots> events_;
    std::unique_ptr<Pinned, FreePinned> host_;
    std::array<std::uint32_t, ResidentDecodeQueue::slots> counts_{};
    bool pending_ = false;
};

}  // namespace strix::core
