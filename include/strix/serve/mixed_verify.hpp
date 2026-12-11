#pragma once

#include "strix/env_flags.hpp"
#include "strix/engine_profile.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <cstdint>
#include <string_view>

namespace strix::serve {

// Width changes can select a different arithmetic route. Keep them out of
// EXACT and qualify the candidate on the admitted backend and weight image.
[[nodiscard]] inline bool cheap_mixed_verify(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
           envcfg::flag("STRIX_SERVE_CHEAP_MIXED_VERIFY", false);
}

// A partially accepted window rebuilds its convolution histories with one device kernel per commit (the existing
// RepairCommittedHistories over every lane) instead of two copies per (visit, stream) per lane (advance_histories:
// ~384 copies per rejecting lane of an Inkling pass). Pure data movement: the kernel stores resident_history_value(),
// the element the per-slot copies store, so every tier keeps its bits, EXACT included (EXACT ids equal, tk54).
// Default ON when the process is configured for two lanes or more (FAST C8 +1.9 %, tk52), OFF at one lane (EXACT C1
// -0.7 %, tk54). `lanes` is the configured slot count: startup configuration, never the live width, so the choice
// cannot move a request's ids. STRIX_SERVE_FUSED_HISTORY_REPAIR: exactly "1" on, any other explicit value off; the
// cheap mixed verify candidate keeps implying it.
struct FusedHistoryRepair {
    bool on = false;
    const char* origin = "default";  // "default" | "explicit" | "cheap-mixed-verify"
};

[[nodiscard]] constexpr bool fused_history_repair_default(unsigned lanes) noexcept { return lanes >= 2U; }

[[nodiscard]] inline FusedHistoryRepair resolve_fused_history_repair(profile::Name tier, unsigned lanes = 1U) {
    if (cheap_mixed_verify(tier)) return {true, "cheap-mixed-verify"};
    const char* raw = envcfg::text("STRIX_SERVE_FUSED_HISTORY_REPAIR");
    if (raw == nullptr) return {fused_history_repair_default(lanes), "default"};
    return {std::string_view(raw) == "1", "explicit"};
}

[[nodiscard]] inline bool fused_history_repair(profile::Name tier, unsigned lanes = 1U) {
    return resolve_fused_history_repair(tier, lanes).on;
}

// The tap extent is a position limit. Count only live rows with a destination.
[[nodiscard]] constexpr unsigned mixed_verify_tap_rows(unsigned position, unsigned rows,
                                                       unsigned tap_capacity) noexcept {
    return position < tap_capacity ? std::min(rows, tap_capacity - position) : 0U;
}

// STRIX_SERVE_WIDE_MIXED_GRAPHS: a mixed verify pass whose append kind is verify and whose rows exceed the model's
// verify rows (CUDA FAST/TURBO fix the kind, so a C8 drafted pass of 9..budget rows) keeps a padded width class up to
// the pass budget instead of running eagerly. The class comes from the shared ladder (padded_verify_width); padding
// rows are masked by the cohort table, so the live rows keep their bits. Default: ON in FAST/TURBO once a decoder
// binds its tier (bind_wide_mixed_graphs_default), OFF otherwise (EXACT, unbound tools); "1"/"0" override.
// Off: the verify capacity stays clamped to the verify rows (incumbent), so drafted rows above it run eagerly.
// Every bind site (device cohort, decoder) passes the process tier; a second bind with another default value is a
// wiring error and throws. unbind_wide_mixed_graphs_default is for host tests only.
[[nodiscard]] inline std::atomic<int>& wide_mixed_graphs_default_slot() noexcept {
    static std::atomic<int> bound{-1};  // -1 unbound, 0 off, 1 on
    return bound;
}
inline void bind_wide_mixed_graphs_default(profile::Name tier) {
    const int value = profile::includes_fast(tier) ? 1 : 0;
    int expected = -1;
    if (!wide_mixed_graphs_default_slot().compare_exchange_strong(expected, value) && expected != value)
        throw std::logic_error("wide mixed graphs default bound twice with different tiers");
}
inline void unbind_wide_mixed_graphs_default() noexcept { wide_mixed_graphs_default_slot().store(-1); }
[[nodiscard]] inline bool wide_mixed_graphs_enabled() {
    return envcfg::flag("STRIX_SERVE_WIDE_MIXED_GRAPHS",
                        wide_mixed_graphs_default_slot().load(std::memory_order_relaxed) == 1, EnvFlagMatch::exact);
}

// Graph capacity of a mixed verify pass: the verify kind is clamped to the model's verify rows unless the wide
// mixed graphs are on; every other kind keeps the pass budget.
[[nodiscard]] constexpr std::uint32_t mixed_graph_capacity(bool verify_kind, std::uint32_t budget,
                                                           std::uint32_t verify_rows, bool wide) noexcept {
    return verify_kind && !wide ? std::min(budget, verify_rows) : budget;
}

}  // namespace strix::serve
