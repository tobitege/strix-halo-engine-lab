#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

inline constexpr std::uint32_t kPairLaneSpecSlots = kCohortServingSlots;

enum class PairLaneSpec { legacy, plain, speculate };

[[nodiscard]] inline PairLaneSpec pair_lane_spec(const char* setting, const char* value) {
    if (!value || std::string_view(value).empty() || std::string_view(value) == "0")
        return PairLaneSpec::legacy;
    if (std::string_view(value) == "plain") return PairLaneSpec::plain;
    if (std::string_view(value) == "1") return PairLaneSpec::speculate;
    throw std::invalid_argument(std::string(setting) + " expects 0, plain or 1");
}

[[nodiscard]] inline PairLaneSpec pair_lane_spec(const char* setting) {
    return pair_lane_spec(setting, envcfg::text(setting));
}

// The lane-speculation regime default (kLaneSpecRegimeMaxLive, cohort_decode.hpp): unset speculates when the engine
// can draft (legacy otherwise); 0, plain and 1 stay explicit. The cohort decoder keeps rounds wider than the regime plain.
[[nodiscard]] inline PairLaneSpec pair_lane_spec_default(const char* setting, const char* value, bool drafts_available) {
    if (!value || std::string_view(value).empty())
        return drafts_available ? PairLaneSpec::speculate : PairLaneSpec::legacy;
    return pair_lane_spec(setting, value);
}

[[nodiscard]] inline PairLaneSpec pair_lane_spec_default(const char* setting, bool drafts_available) {
    return pair_lane_spec_default(setting, envcfg::text(setting), drafts_available);
}

inline constexpr char kPairLaneSpecRegimeEnv[] = "STRIX_SERVE_MIXED_ROUNDS";
inline constexpr char kDrafterInflightEnv[] = "STRIX_SERVE_DRAFTER_INFLIGHT";

struct PairLaneSpecSelection {
    PairLaneSpec mode = PairLaneSpec::legacy;
    bool regime = false;
    const char* refusal = nullptr;
};

// A server can trial the shared default without changing the incumbent value of its own switch.
[[nodiscard]] inline PairLaneSpecSelection opt_in_pair_lane_spec(
    const char* setting, const char* value, const char* opt_in, const char* unavailable) {
    if (!envcfg::parse_flag(opt_in, false)) return {pair_lane_spec(setting, value)};
    if (value && *value) return {pair_lane_spec(setting, value), false, "explicit-lane-spec"};
    return {pair_lane_spec_default(setting, value, unavailable == nullptr), unavailable == nullptr, unavailable};
}

// Zero leaves the backend's context policy in place. A positive cap can only reduce it.
[[nodiscard]] inline std::uint32_t pair_drafter_inflight_cap(const char* value) {
    if (!value || !*value) return 0U;
    const std::string_view text(value);
    std::uint32_t cap = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), cap);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || cap > kPairLaneSpecSlots)
        throw std::invalid_argument(std::string(kDrafterInflightEnv) + " expects 0.." + std::to_string(kPairLaneSpecSlots));
    return cap;
}

[[nodiscard]] inline const char* pair_drafter_refusal(std::uint32_t slots, bool cohort_requested,
                                                     bool drafter_enabled, bool assets, bool context_capacity) {
    if (slots < 2U) return "native-single-slot";
    if (!cohort_requested) return "cohort-disabled";
    if (!drafter_enabled) return "drafter-disabled";
    if (!assets) return "drafter-assets-missing";
    if (!context_capacity) return "drafter-context-capacity-zero";
    return nullptr;
}

[[nodiscard]] inline const char* pair_lane_spec_name(PairLaneSpec mode) {
    switch (mode) {
    case PairLaneSpec::legacy: return "legacy";
    case PairLaneSpec::plain: return "plain";
    case PairLaneSpec::speculate: return "on";
    }
    return "legacy";
}

[[nodiscard]] constexpr std::uint32_t pair_round_rows(PairLaneSpec mode, std::uint32_t slots,
                                                       std::uint32_t physical_rows) {
    return mode == PairLaneSpec::legacy ? physical_rows : std::max(physical_rows, slots * 2U);
}

// Diagnostic for the explicit step trace. The prompt key matches a request
// across solo and concurrent runs even when completion order changes.
inline void trace_pair_lane_ids(std::span<const std::uint32_t> prompt, const CohortResult& result) {
    if (!result.error.empty()) return;
    std::uint64_t key = 14695981039346656037ULL;
    for (const auto token : prompt) key = (key ^ token) * 1099511628211ULL;
    std::string line = "pair-lane-ids " + std::to_string(key);
    for (const auto token : result.ids) line += " " + std::to_string(token);
    std::fprintf(stderr, "%s\n", line.c_str());
}

// Cold proposal cap for the explicit spec-on arm. Evaluate positive depths
// with the padded number of physical verify passes, the per-round proposal
// wall, and geometric prefix survival. The shared RowPlanner may buy fewer
// rows once it sees the offers and each lane's observed acceptance.
inline void configure_pair_lane_spec(CohortConfig& config, std::uint32_t slots, std::uint32_t physical_rows,
                                     std::uint32_t draft_batch_lanes, double draft_batch_ms, double draft_depth_ms,
                                     bool seed_from_catchup = false) {
    if (physical_rows == 0U || draft_batch_lanes == 0U)
        throw std::invalid_argument("pair lane pricing needs target and draft capacity");
    const auto budget = pair_round_rows(PairLaneSpec::speculate, slots, physical_rows);
    config.max_draft_by_live.assign(slots, 0U);
    config.round_arms.enabled = false;
    config.verify_first_device_draft = true;
    // A catch-up seed serves the first draft without a proposal forward. For
    // this route also price the anchors-only arm: the same verify and catch-up
    // machinery maintains the chain at depth zero. Use actual tail widths so
    // a partial target pass can use its own warm graph price, when available.
    const auto verify_cost = [&](std::uint32_t live, std::uint32_t window) {
        const auto pass_cost = [&](std::uint32_t lanes) {
            if (lanes == 0U) return 0.0;
            const auto rows = lanes * window;
            const auto prices = config.prior.measured_verify_ms;
            const double measured = rows <= prices.size() ? prices[rows - 1U] : 0.0;
            if (seed_from_catchup && measured > 0.0 && std::isfinite(measured)) return measured;
            return config.prior.fixed_ms + config.prior.row_ms * rows + config.prior.lane_ms * lanes;
        };
        const auto lanes_per_pass = physical_rows / window;
        return (live / lanes_per_pass) * pass_cost(lanes_per_pass) + pass_cost(live % lanes_per_pass);
    };
    for (std::uint32_t live = 1; live <= slots; ++live) {
        double best_rate = seed_from_catchup ? live / verify_cost(live, 1U) : 0.0;
        double survival = 1.0, emitted = 1.0;
        const auto draft_passes = (live + draft_batch_lanes - 1U) / draft_batch_lanes;
        const auto cap = std::min({config.max_draft, physical_rows - 1U, budget / live - 1U});
        for (std::uint32_t depth = 1; depth <= cap; ++depth) {
            // Keep the legacy cost evaluation order for existing callers.
            const auto lanes_per_pass = physical_rows / (depth + 1U);
            const auto passes = (live + lanes_per_pass - 1U) / lanes_per_pass;
            const double verify = seed_from_catchup ? verify_cost(live, depth + 1U) : config.prior.fixed_ms * passes +
                (config.prior.row_ms * (depth + 1U) + config.prior.lane_ms) * live;
            const auto proposals = depth - (seed_from_catchup ? 1U : 0U);
            const double draft = proposals == 0U ? 0.0 : draft_passes *
                (draft_batch_ms * (seed_from_catchup ? proposals : 1U) + draft_depth_ms * proposals);
            emitted += (survival *= config.accept_prior);
            const double rate = emitted * live / (verify + draft);
            if (rate > best_rate) {
                best_rate = rate;
                config.max_draft_by_live[live - 1U] = depth;
            }
        }
    }
}

}  // namespace strix::serve
