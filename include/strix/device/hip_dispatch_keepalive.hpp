#pragma once
// HIP binding of the dispatch keepalive (dispatch_keepalive.hpp): every tick launches one empty 32-lane workgroup on a
// private non-blocking stream of the owner's device (a write-value packet also works, about 0.1 us later per wait in
// the bench; an event record does not ring a doorbell). HIP-compiled translation units only.
// Default period 40 us: below the shortest wait that lost the doorbell state in the bench (53 us), with the 1 us
// timer slack and the spin margin of the thread. DeepSeek V4.1 pair decode (2 rounds, ms/step N1 / N8): off 37.67 /
// 76.81, 25 us 36.68 / 76.22, 40 us 36.66 / 75.86, 60 us 36.80 / 76.27 (a faster tick slows the step's kernels: N8
// kernel time +1.1 ms/step at 25 us). STRIX_DISPATCH_KEEPALIVE_US overrides it (0 = off).
#include <hip/hip_runtime.h>

#include <chrono>
#include <memory>
#include <stdexcept>

#include "strix/device/dispatch_keepalive.hpp"
#include "strix/levers.hpp"

namespace strix::device {

inline constexpr std::uint32_t kHipKeepaliveDefaultUs = 40U;

namespace keepalive_detail {
template<int>
__global__ void tick_kernel() {}

struct HipTick {
    hipStream_t stream = nullptr;
    int device = 0;
    bool bound = false;
    bool operator()() {
        if (!bound) {
            if (hipSetDevice(device) != hipSuccess) return false;
            bound = true;
        }
        tick_kernel<0><<<1, 32, 0, stream>>>();
        return hipGetLastError() == hipSuccess;
    }
};
}  // namespace keepalive_detail

class HipDispatchKeepalive {
public:
    // nullptr when the policy is off. Throws on a stream that cannot be created.
    [[nodiscard]] static std::unique_ptr<HipDispatchKeepalive> make(const KeepalivePolicy& policy) {
        if (!policy.on()) return nullptr;
        return std::unique_ptr<HipDispatchKeepalive>(new HipDispatchKeepalive(policy));
    }
    // The process policy: STRIX_DISPATCH_KEEPALIVE_US, else the HIP default.
    [[nodiscard]] static KeepalivePolicy policy() {
        return resolve_dispatch_keepalive(kHipKeepaliveDefaultUs, ::strix::levers::raw("STRIX_DISPATCH_KEEPALIVE_US"));
    }
    HipDispatchKeepalive(const HipDispatchKeepalive&) = delete;
    HipDispatchKeepalive& operator=(const HipDispatchKeepalive&) = delete;
    ~HipDispatchKeepalive() {
        keepalive_.reset();  // joins the thread before the stream goes
        if (stream_) {
            (void)hipStreamSynchronize(stream_);
            (void)hipStreamDestroy(stream_);
        }
    }
    using Scope = DispatchKeepalive<keepalive_detail::HipTick>::Scope;
    [[nodiscard]] Scope scope() { return keepalive_->scope(); }
    [[nodiscard]] std::uint64_t ticks() const noexcept { return keepalive_->ticks(); }
    [[nodiscard]] bool failed() const noexcept { return keepalive_->failed(); }

private:
    explicit HipDispatchKeepalive(const KeepalivePolicy& policy) {
        int device = 0;
        if (hipGetDevice(&device) != hipSuccess || hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess)
            throw std::runtime_error("dispatch keepalive: cannot create its stream");
        keepalive_ = std::make_unique<DispatchKeepalive<keepalive_detail::HipTick>>(
            std::chrono::microseconds(policy.period_us), keepalive_detail::HipTick{stream_, device, false});
    }
    hipStream_t stream_ = nullptr;
    std::unique_ptr<DispatchKeepalive<keepalive_detail::HipTick>> keepalive_;
};

}  // namespace strix::device
