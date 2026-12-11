#pragma once

// Request-lifecycle binding of the dispatch keepalive (strix/device/dispatch_keepalive_owner.hpp), shared by every
// Qwen entry that serves a request: the plain CLI request, the HTTP single-request binding and the HTTP cohort binding.
// SDK-free; the HIP factory is only referenced through open_hip_dispatch_keepalive().
//
// Policy (one place): the keepalive is leased while EXACTLY ONE request is live (the C1 regime) and released the
// moment the live count is anything else (0 = idle, >=2 = cohort). The lease is HELD across steps; it is never taken
// or dropped per step (arming per cohort step measured -8 % at C1 and -2.6 % at C4, while one lease for the plain CLI
// C1 request measured -0.94 / -1.36 / -1.50 ms/token for EXACT / FAST / TURBO, gfx1151 Q4_K 256 tokens, ABBA, ids
// equal). STRIX_DISPATCH_KEEPALIVE_US decides the period on every route: 0 = no owner, so no lease is ever taken; an
// explicit value applies to all three bindings through the same owner factory.
// Scheduling only: no kernel, byte or order of the request changes.

#include "strix/device/dispatch_keepalive_owner.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace strix::device {

// The lease regime: a lease is wanted exactly when one request is live.
[[nodiscard]] constexpr bool dispatch_keepalive_lease_wanted(std::size_t live_requests) noexcept {
    return live_requests == 1U;
}

class DispatchKeepaliveLifecycle {
public:
    // `owner` may be empty (keepalive off): every call is then a no-op and nothing is ever leased.
    explicit DispatchKeepaliveLifecycle(std::unique_ptr<DispatchKeepaliveOwner> owner = {}, std::string receipt = {})
        : owner_(std::move(owner)), receipt_(std::move(receipt)) {}
    DispatchKeepaliveLifecycle(const DispatchKeepaliveLifecycle&) = delete;
    DispatchKeepaliveLifecycle& operator=(const DispatchKeepaliveLifecycle&) = delete;
    ~DispatchKeepaliveLifecycle() { release(); }  // the lease goes before the owner (member order)

    // Report the number of live requests. Takes the lease on entering the C1 regime, keeps it while it holds, and
    // releases it on leaving. Idempotent: repeated reports of the same regime never re-lease.
    void live(std::size_t live_requests) {
        if (!owner_) return;
        if (dispatch_keepalive_lease_wanted(live_requests)) {
            if (!lease_) {
                lease_ = owner_->lease();
                ++leases_taken_;
            }
        } else {
            release();
        }
    }
    void release() noexcept { lease_.reset(); }

    [[nodiscard]] bool enabled() const noexcept { return owner_ != nullptr; }  // false: STRIX_DISPATCH_KEEPALIVE_US=0
    [[nodiscard]] bool armed() const noexcept { return lease_ != nullptr; }
    [[nodiscard]] std::uint64_t leases_taken() const noexcept { return leases_taken_; }
    // "dispatch keepalive: period=40us (default)" / "... off (STRIX_DISPATCH_KEEPALIVE_US)"
    [[nodiscard]] const std::string& receipt() const noexcept { return receipt_; }

private:
    std::unique_ptr<DispatchKeepaliveOwner> owner_;
    std::string receipt_;
    std::shared_ptr<void> lease_;
    std::uint64_t leases_taken_ = 0;
};

// Opens the lifecycle over a backend factory (`make_owner(std::string* receipt)` -> unique_ptr<DispatchKeepaliveOwner>,
// empty when off). Every route opens it through here, so one policy resolution serves all of them.
template<class MakeOwner>
[[nodiscard]] std::unique_ptr<DispatchKeepaliveLifecycle> open_dispatch_keepalive(MakeOwner&& make_owner) {
    std::string receipt;
    std::unique_ptr<DispatchKeepaliveOwner> owner = make_owner(&receipt);
    return std::make_unique<DispatchKeepaliveLifecycle>(std::move(owner), std::move(receipt));
}

// The HIP binding: period and on/off from STRIX_DISPATCH_KEEPALIVE_US (0 = off).
[[nodiscard]] inline std::unique_ptr<DispatchKeepaliveLifecycle> open_hip_dispatch_keepalive() {
    return open_dispatch_keepalive([](std::string* receipt) { return make_hip_dispatch_keepalive(receipt); });
}

}  // namespace strix::device
