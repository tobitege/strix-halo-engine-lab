#pragma once

#include "strix/serve/cohort_host_timing.hpp"
#include "strix/device/runtime.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>

#if defined(__HIPCC__)
#define STRIX_MAILBOX_RT(name) hip##name
#else
#define STRIX_MAILBOX_RT(name) cuda##name
#endif

namespace strix::serve {

// Snapshots belong to the producer stream. Its next forward may overwrite
// the model's buffers as soon as the snapshot is recorded. Host visibility is
// fenced on a dedicated copy stream with no join back to the producer.
class DeviceDecodeMailbox {
public:
    using Stream = device::native::Stream;

    explicit DeviceDecodeMailbox(std::size_t capacity)
        : snapshot_(capacity) {
        try {
            device::native::check(STRIX_MAILBOX_RT(EventCreateWithFlags)(&ready_,
                STRIX_MAILBOX_RT(EventDisableTiming)), "allocate decode producer event");
#if defined(__HIPCC__)
            constexpr auto flags = hipEventDisableTiming | hipEventReleaseToSystem;
#else
            constexpr auto flags = cudaEventDisableTiming | cudaEventBlockingSync;
#endif
            device::native::check(STRIX_MAILBOX_RT(EventCreateWithFlags)(&done_, flags),
                                  "allocate decode copy event");
#if defined(__HIPCC__)
            device::native::check(hipHostMalloc(&host_, capacity * sizeof(std::uint32_t)),
                                  "allocate pinned decode reply");
#else
            device::native::check(cudaMallocHost(&host_, capacity * sizeof(std::uint32_t)),
                                  "allocate pinned decode reply");
#endif
            std::uninitialized_default_construct_n(static_cast<std::uint32_t*>(host_), capacity);
        } catch (...) {
            (void)STRIX_MAILBOX_RT(GetLastError)();
            destroy();
            throw;
        }
    }

    DeviceDecodeMailbox(const DeviceDecodeMailbox&) = delete;
    DeviceDecodeMailbox& operator=(const DeviceDecodeMailbox&) = delete;

    ~DeviceDecodeMailbox() {
        discard();
        destroy();
    }

    template <class Snapshot>
    void submit(Stream producer, std::size_t words, Snapshot&& fill) {
        if (count_ != 0U || words == 0U || words > snapshot_.span().size())
            throw std::logic_error("invalid decode mailbox submission");
        producer_ = producer;
        count_ = words;
        fill(snapshot_.span().first(words));
        device::native::check(STRIX_MAILBOX_RT(EventRecord)(ready_, producer), "record decode snapshot");
        device::native::check(STRIX_MAILBOX_RT(StreamWaitEvent)(transfer_.get(), ready_, 0U),
                              "wait for decode snapshot");
        device::native::copy(host_, snapshot_.data(), words * sizeof(std::uint32_t),
                             device::native::device_to_host, transfer_.get());
        device::native::check(STRIX_MAILBOX_RT(EventRecord)(done_, transfer_.get()), "record decode copy");
    }

    [[nodiscard]] std::span<const std::uint32_t> receive() {
        if (count_ == 0U) throw std::logic_error("decode mailbox has no pending reply");
        const CohortHostTimingScope::ReplyWait timing(true);
        device::native::check(STRIX_MAILBOX_RT(EventSynchronize)(done_), "receive decode copy");
        const std::span<const std::uint32_t> result{static_cast<const std::uint32_t*>(host_), count_};
        count_ = 0U;
        return result;
    }

    void discard() noexcept {
        if (count_ == 0U) return;
        const auto producer_status = STRIX_MAILBOX_RT(StreamSynchronize)(producer_);
        const auto transfer_status = STRIX_MAILBOX_RT(StreamSynchronize)(transfer_.get());
        if (producer_status != STRIX_MAILBOX_RT(Success) || transfer_status != STRIX_MAILBOX_RT(Success))
            std::terminate();  // the snapshot or pinned address may still be borrowed
        count_ = 0U;
    }

private:
    void destroy() noexcept {
        if (ready_) (void)STRIX_MAILBOX_RT(EventDestroy)(ready_);
        if (done_) (void)STRIX_MAILBOX_RT(EventDestroy)(done_);
#if defined(__HIPCC__)
        if (host_) (void)hipHostFree(host_);
#else
        if (host_) (void)cudaFreeHost(host_);
#endif
    }

    device::native::Buffer<std::uint32_t> snapshot_;
    device::native::StreamOwner transfer_;
    Stream producer_{};
    STRIX_MAILBOX_RT(Event_t) ready_{}, done_{};
    void* host_ = nullptr;
    std::size_t count_ = 0U;
};

}  // namespace strix::serve
#undef STRIX_MAILBOX_RT
#endif
