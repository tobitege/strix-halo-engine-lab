#pragma once

#include "strix/env_flags.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::serve {

// Keep the incumbent capture plan until the alternative prefill has been admitted.
// Callers preserve captures requested explicitly and captures for an observed or
// declared reusable prefix.
struct PrefillSnapshotPolicy {
    bool defer_on_admission = false;

    [[nodiscard]] static constexpr PrefillSnapshotPolicy for_request(
        bool enabled, bool optional_capture, std::uint32_t shared_rows,
        std::uint32_t stable_rows, std::uint32_t block_rows) noexcept {
        return {enabled && optional_capture && shared_rows == 0U && stable_rows < block_rows};
    }

    [[nodiscard]] constexpr bool permits_prefill(std::size_t pending_count) const noexcept {
        return pending_count == 0U || defer_on_admission;
    }

    [[nodiscard]] std::size_t release_if_admitted(bool admitted, std::vector<std::uint32_t>& pending) const noexcept {
        if (!admitted || !defer_on_admission) return 0U;
        const auto count = pending.size();
        pending.clear();
        return count;
    }
};

inline bool prefill_snapshot_deferral_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_DEFER_UNSHARED_PREFILL_SNAPSHOTS", false, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve
