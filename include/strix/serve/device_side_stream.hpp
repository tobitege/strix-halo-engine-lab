#pragma once

#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__)
#define STRIX_SIDE_RT(name) hip##name
#else
#define STRIX_SIDE_RT(name) cuda##name
#endif

namespace strix::serve {

// Borrow the compute stream from a serial forward owner. A fork waits for
// prior compute; the caller's independent work can run on either branch.
// The join orders the next compute consumer and the owner's completion fence.
class DeviceSideStream {
    using Stream = device::native::Stream;
    using Event = STRIX_SIDE_RT(Event_t);

public:
    DeviceSideStream() = default;
    DeviceSideStream(const DeviceSideStream&) = delete;
    DeviceSideStream& operator=(const DeviceSideStream&) = delete;

    ~DeviceSideStream() {
        drain_on_error();
        for (auto& fence : fences_) destroy(fence);
        if (side_) (void)STRIX_SIDE_RT(StreamDestroy)(side_);
    }

    template <class SideWork, class MainWork>
    [[nodiscard]] bool run(Stream main, SideWork side_work, MainWork main_work) {
        if (!enabled()) return false;
        if (used_ != 0U && main_ != main) throw std::logic_error("serve side stream changed compute owners");
        STRIX_SIDE_RT(StreamCaptureStatus) capture{};
        device::native::check(STRIX_SIDE_RT(StreamIsCapturing)(main, &capture), "query serve stream capture");
        if (capture != STRIX_SIDE_RT(StreamCaptureStatusNone) || !reserve()) return false;
        const bool side_first = submit_side_first();
        main_ = main;
        const auto fence = fences_[used_++];
        try {
            device::native::check(STRIX_SIDE_RT(EventRecord)(fence.ready, main), "record serve stream fork");
            if (!side_first) main_work();
            device::native::check(STRIX_SIDE_RT(StreamWaitEvent)(side_, fence.ready, 0), "wait for serve producer");
            side_work(side_);
            device::native::check(STRIX_SIDE_RT(EventRecord)(fence.done, side_), "record serve side completion");
            if (side_first) main_work();
            device::native::check(STRIX_SIDE_RT(StreamWaitEvent)(main, fence.done, 0), "join serve side stream");
            return true;
        } catch (...) {
            drain_on_error();
            throw;
        }
    }

    // Only after the owner has consumed its compute-stream completion. HIP
    // events must be complete before recording them again, even on one stream.
    void retire() noexcept { used_ = 0U; }

    void drain_on_error() noexcept {
        if (used_ == 0U) return;
        // A failed enqueue may leave an unjoined side branch borrowing scratch.
        const auto side_status = STRIX_SIDE_RT(StreamSynchronize)(side_);
        const auto main_status = STRIX_SIDE_RT(StreamSynchronize)(main_);
        if (side_status != STRIX_SIDE_RT(Success) || main_status != STRIX_SIDE_RT(Success)) std::terminate();
        retire();
    }

private:
    struct Fence { Event ready{}, done{}; };

    static bool enabled() {
        static const bool value = envcfg::flag("STRIX_SERVE_STREAM_OVERLAP", true, EnvFlagMatch::exact);
        return value;
    }

    static bool submit_side_first() {
        static const bool value = envcfg::flag("STRIX_SERVE_SIDE_FIRST", false, EnvFlagMatch::exact);
        return value;
    }

    static void destroy(Fence fence) noexcept {
        if (fence.ready) (void)STRIX_SIDE_RT(EventDestroy)(fence.ready);
        if (fence.done) (void)STRIX_SIDE_RT(EventDestroy)(fence.done);
    }

    [[nodiscard]] bool reserve() {
        if (!side_) {
            if (unavailable_) return false;
            Stream created{};
            if (STRIX_SIDE_RT(StreamCreateWithFlags)(&created, STRIX_SIDE_RT(StreamNonBlocking)) != STRIX_SIDE_RT(Success)) {
                (void)STRIX_SIDE_RT(GetLastError)();
                unavailable_ = true;
                return false;
            }
            side_ = created;
        }
        if (used_ < fences_.size()) return true;
        auto& fence = fences_.emplace_back();
        if (STRIX_SIDE_RT(EventCreateWithFlags)(&fence.ready, STRIX_SIDE_RT(EventDisableTiming)) == STRIX_SIDE_RT(Success) &&
            STRIX_SIDE_RT(EventCreateWithFlags)(&fence.done, STRIX_SIDE_RT(EventDisableTiming)) == STRIX_SIDE_RT(Success))
            return true;
        (void)STRIX_SIDE_RT(GetLastError)();
        destroy(fence);
        fences_.pop_back();
        return false;
    }

    Stream side_{}, main_{};
    std::vector<Fence> fences_;
    std::size_t used_ = 0U;
    bool unavailable_ = false;
};

}  // namespace strix::serve
#undef STRIX_SIDE_RT
#endif
