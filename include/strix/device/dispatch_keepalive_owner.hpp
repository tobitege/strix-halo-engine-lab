#pragma once

// SDK-free handle of a backend dispatch keepalive (strix/device/dispatch_keepalive.hpp) for host translation units
// that are not compiled as device code (engine entries, serve adapters). The backend defines the factory in its
// runtime library; a caller holds a lease while device work it enqueued far ahead is in flight. Scheduling only:
// the keepalive never touches the caller's streams, kernels or bytes. Every lease must be released before its owner.

#include <memory>
#include <string>

namespace strix::device {

class DispatchKeepaliveOwner {
public:
    virtual ~DispatchKeepaliveOwner() = default;
    // Arms the keepalive until the returned token is released (nested leases keep it armed until the last one goes).
    [[nodiscard]] virtual std::shared_ptr<void> lease() = 0;
};

// A lease of `owner`, or an empty token when there is no owner (the keepalive is off).
[[nodiscard]] inline std::shared_ptr<void> lease_dispatch_keepalive(DispatchKeepaliveOwner* owner) {
    return owner ? owner->lease() : std::shared_ptr<void>{};
}

// The keepalive is a per-regime lever: an engine takes a lease only on the routes where it measured a win (the
// route's comment carries the table); STRIX_DISPATCH_KEEPALIVE_US (0 = off, N = period in us) decides on those routes.

// HIP runtime (src/device/hip_dispatch_keepalive_owner.hip): resolves the HIP policy on the current device and returns
// its owner, nullptr when off. `receipt` (optional) receives the policy line, e.g.
// "dispatch keepalive: period=40us (default)" or "dispatch keepalive: off (STRIX_DISPATCH_KEEPALIVE_US)".
[[nodiscard]] std::unique_ptr<DispatchKeepaliveOwner> make_hip_dispatch_keepalive(std::string* receipt = nullptr);

}  // namespace strix::device
