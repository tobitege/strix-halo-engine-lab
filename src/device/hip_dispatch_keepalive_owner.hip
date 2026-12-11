// HIP binding of the SDK-free keepalive handle (strix/device/dispatch_keepalive_owner.hpp) over the shared HIP
// keepalive (strix/device/hip_dispatch_keepalive.hpp).
#include "strix/device/dispatch_keepalive_owner.hpp"
#include "strix/device/hip_dispatch_keepalive.hpp"

namespace strix::device {
namespace {

class HipDispatchKeepaliveOwner final : public DispatchKeepaliveOwner {
public:
    explicit HipDispatchKeepaliveOwner(std::unique_ptr<HipDispatchKeepalive> keepalive) : keepalive_(std::move(keepalive)) {}
    [[nodiscard]] std::shared_ptr<void> lease() override {
        return std::make_shared<HipDispatchKeepalive::Scope>(keepalive_->scope());
    }

private:
    std::unique_ptr<HipDispatchKeepalive> keepalive_;
};

}  // namespace

std::unique_ptr<DispatchKeepaliveOwner> make_hip_dispatch_keepalive(std::string* receipt) {
    const auto policy = HipDispatchKeepalive::policy();
    if (receipt) *receipt = keepalive_receipt(policy);
    auto keepalive = HipDispatchKeepalive::make(policy);
    if (!keepalive) return nullptr;
    return std::make_unique<HipDispatchKeepaliveOwner>(std::move(keepalive));
}

}  // namespace strix::device
