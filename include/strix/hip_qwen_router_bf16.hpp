#pragma once

#include "strix/mapped_model_file.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/uma_owner_inventory.hpp"

#include <memory>
#include <vector>

namespace strix::moe_core {
class SharedRouterGateBinding;
}

namespace strix {
// Owns only newly generated copies, never the original F32 or pack storage.
// Registration is retired before freeing its device backing.
class HipQwenRouterBf16 {
public:
    struct Copy {
        const void* original = nullptr;
        void* device = nullptr;
        std::uint64_t bytes = 0, lease = 0;
    };
    std::vector<Copy> copies;
    std::vector<Copy> shared_gate_copies;
    std::uint64_t bytes = 0, skipped = 0, reused = 0;
    HipQwenRouterBf16() = default;
    HipQwenRouterBf16(const HipQwenRouterBf16&) = delete;
    HipQwenRouterBf16& operator=(const HipQwenRouterBf16&) = delete;
    ~HipQwenRouterBf16();
    [[nodiscard]] UmaOwnerInventory owner_inventory(std::shared_ptr<const HipQwenRouterBf16> owner) const;
};
[[nodiscard]] std::shared_ptr<const HipQwenRouterBf16> load_hip_qwen_router_bf16(
    const MappedModelFile&, const ModelManifest&, const ModelRuntimeBinding&, bool enabled, bool shared_gate = false);
// Publishes the owner's F32 scalar gate rows into the binding its route launchers were registered with (once per
// load, before the first launch). False when the owner holds no gate rows; throws if the binding is already published.
// The caller creates the binding before it registers its launchers (HipLauncherCatalogConfig::shared_router_gate).
[[nodiscard]] std::shared_ptr<moe_core::SharedRouterGateBinding> make_hip_shared_router_gate_binding();
bool bind_hip_shared_router_gate(const std::shared_ptr<moe_core::SharedRouterGateBinding>& binding,
    const std::shared_ptr<const HipQwenRouterBf16>& owner);
[[nodiscard]] std::uint64_t hip_shared_router_gate_reservation(const ModelManifest&);
} // namespace strix
