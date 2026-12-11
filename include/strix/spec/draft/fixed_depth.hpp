#pragma once
#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace strix::spec::draft {

// Fixed proposal depth (STRIX_SPEC_FIXED_DEPTH = K in 1..63, unset or 0 = off).
// A fixed-K round drafts K rows every round, whatever the arbiter, the
// confidence row prior or the measured depth arms would pick, capped only by
// the block, the rows the verify pass can hold and the tokens still owed.
// Emitted ids never depend on it: greedy verification keeps the target's
// tokens, so depth only changes how many rows each round verifies.
inline constexpr std::uint32_t kFixedDepthMax = 63U;

struct FixedDepthCaps {
    std::uint32_t max_block = 0;  // block rows including the anchor (depth <= max_block - 1)
    std::uint32_t max_rows = 0;   // verify rows available to this lane (depth <= max_rows - 1)
    std::uint32_t remaining = 0;  // tokens still owed (depth <= remaining - 1, the bonus row is always emitted)
    std::uint32_t chain_max_k = kFixedDepthMax;
};

// The depth a fixed-K round drafts; 0 when off or when no row fits.
[[nodiscard]] constexpr std::uint32_t fixed_depth_k(std::uint32_t fixed, FixedDepthCaps caps) noexcept {
    if (fixed == 0U || caps.max_block < 2U || caps.max_rows < 2U || caps.remaining < 2U) return 0U;
    return std::min({fixed, caps.max_block - 1U, caps.max_rows - 1U, caps.remaining - 1U, caps.chain_max_k});
}

// Process-wide switch, read once and printed once as a startup receipt.
[[nodiscard]] inline std::uint32_t fixed_depth() {
    static const std::uint32_t value = [] {
        const auto k = envcfg::number<std::uint32_t>("STRIX_SPEC_FIXED_DEPTH", 0U, 0U, kFixedDepthMax);
        if (k != 0U) std::fprintf(stderr, "strix-spec-fixed-depth/v1 k=%u trim=off arbiter_depth=off\n", k);
        return k;
    }();
    return value;
}

// Per-lane admission of the fixed depth (STRIX_SPEC_FIXED_DEPTH_MIN_ACCEPT = x, draft tokens a lane is expected
// to keep per round at depth K; unset or 0 = every lane runs K). A lane below x keeps the incumbent priced depth,
// so K serves the high-acceptance lanes it pays for and not the others. Read once, printed once.
[[nodiscard]] inline double fixed_depth_min_accept() {
    static const double value = [] {
        const auto x = envcfg::number<double>("STRIX_SPEC_FIXED_DEPTH_MIN_ACCEPT", 0.0, 0.0,
                                              static_cast<double>(kFixedDepthMax));
        if (fixed_depth() != 0U)
            std::fprintf(stderr, "strix-spec-fixed-depth-gate/v1 min_accept=%.3f%s\n", x,
                         x > 0.0 ? "" : " every_lane=1");
        return x;
    }();
    return value;
}

// Priced fixed depth (STRIX_SPEC_FIXED_DEPTH_PRICED = 1, default 0 = forced). Off: an admitted fixed-K shape is
// taken whatever its price. On: the untrimmed fixed-K shape is one more candidate of the incumbent priced chooser
// (same price, same expected-gain rule), so K runs only in the rounds where its priced yield beats the incumbent
// depths. Depth only changes how many rows a round verifies, never the emitted ids. Read once, printed once.
[[nodiscard]] inline bool fixed_depth_priced() {
    static const bool value = [] {
        const bool on = envcfg::flag("STRIX_SPEC_FIXED_DEPTH_PRICED", false, EnvFlagMatch::exact);
        if (fixed_depth() != 0U)
            std::fprintf(stderr, "strix-spec-fixed-depth-priced/v1 priced=%u "
                         "sites=round_depth,measured_depth,round_work,block_trim,block_arbiter,proposal_planner\n",
                         on ? 1U : 0U);
        return on;
    }();
    return value;
}

// The depth a chooser forces: K when the fixed depth is forced, 0 when it is off or priced. Every chooser that
// forces K reads this one value; the sites that only offer K as a candidate read fixed_depth().
[[nodiscard]] constexpr std::uint32_t forced_fixed_depth(std::uint32_t fixed, bool priced) noexcept {
    return priced ? 0U : fixed;
}
[[nodiscard]] inline std::uint32_t forced_fixed_depth() { return forced_fixed_depth(fixed_depth(), fixed_depth_priced()); }

}  // namespace strix::spec::draft
