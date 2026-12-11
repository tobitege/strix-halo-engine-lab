#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <optional>
#include <ostream>

#include "strix/env_flags.hpp"

namespace strix::device {

// One switch for lazy resident KV and every budget change that serves it (host-clamped free memory, pretile
// headroom, INT8 capacity policy, slot-0 admission, round-draft headroom). The default follows the serving
// backend: ON where the KV lives in host memory shared with the device (HIP gfx1151 integrated), OFF everywhere
// else (CUDA keeps its eager KV and INT8 capacity policy; a process no serve load bound keeps the eager
// incumbent). An explicit 0/1 wins on every backend.
inline constexpr char kServeKvLazy[] = "STRIX_SERVE_KV_LAZY";

enum class ServedKvLazyOrigin { env, hip_integrated_default, eager_default };

struct ServedKvLazy {
    bool on = false;
    ServedKvLazyOrigin origin = ServedKvLazyOrigin::eager_default;
};

[[nodiscard]] constexpr const char* served_kv_lazy_origin_name(ServedKvLazyOrigin origin) {
    switch (origin) {
    case ServedKvLazyOrigin::env: return "env";
    case ServedKvLazyOrigin::hip_integrated_default: return "default:hip-gfx1151-integrated";
    case ServedKvLazyOrigin::eager_default: return "default:eager";
    }
    return "default:eager";
}

// Pure resolver: `raw` is the environment value (null or empty = unset), `hip_integrated` the backend fact.
// A set value keeps the switch's historical parse (byte 0 == '1' enables), whatever the backend.
[[nodiscard]] inline ServedKvLazy resolve_served_kv_lazy(const char* raw, bool hip_integrated) {
    if (raw != nullptr && raw[0] != '\0') return {envcfg::parse_flag(raw, false), ServedKvLazyOrigin::env};
    return hip_integrated ? ServedKvLazy{true, ServedKvLazyOrigin::hip_integrated_default} : ServedKvLazy{};
}

// The backend fact for the process: false until a serve load binds it (device::native::bind_served_kv_lazy).
[[nodiscard]] inline std::atomic<bool>& served_kv_hip_integrated() {
    static std::atomic<bool> fact{false};
    return fact;
}

[[nodiscard]] inline ServedKvLazy served_kv_lazy_resolution() {
    const char* raw = envcfg::lookup_unrecorded(kServeKvLazy);
    const auto resolved = resolve_served_kv_lazy(raw, served_kv_hip_integrated().load(std::memory_order_relaxed));
    envcfg::record(kServeKvLazy, raw, resolved.on ? "1" : "0");
    return resolved;
}

[[nodiscard]] inline bool served_kv_lazy() { return served_kv_lazy_resolution().on; }

// Binds the backend fact for the process and prints the one startup receipt line (value and origin).
inline ServedKvLazy bind_served_kv_lazy(bool hip_integrated, std::ostream& receipt) {
    served_kv_hip_integrated().store(hip_integrated, std::memory_order_relaxed);
    const auto resolved = served_kv_lazy_resolution();
    receipt << "[serve] " << kServeKvLazy << '=' << (resolved.on ? 1 : 0)
            << " origin=" << served_kv_lazy_origin_name(resolved.origin) << '\n';
    return resolved;
}

struct MemoryBudgetSnapshot {
    std::size_t free = 0U;  // available for planning, before the serving headroom
    std::size_t total = 0U;
    std::size_t device_free = 0U;
    std::optional<std::size_t> host_available;
};

// The native usage (total - free) remains unchanged after constraining the
// budget to host RAM. This keeps explicit device-byte caps from charging
// unrelated host memory as resident device allocations.
[[nodiscard]] inline MemoryBudgetSnapshot memory_budget_snapshot(
    std::size_t device_free, std::size_t device_total, std::optional<std::size_t> host_available = {}) {
    device_free = std::min(device_free, device_total);
    const auto free = std::min(device_free, host_available.value_or(device_free));
    return {free, device_total - (device_free - free), device_free, host_available};
}

}  // namespace strix::device
