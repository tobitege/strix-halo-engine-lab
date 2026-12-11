#pragma once

#include "strix/serve/json.hpp"
#include "strix/serve/pair_lane_spec.hpp"

#include <cmath>
#include <vector>

namespace strix::serve {

// Frozen measurements from the same layout, transport and drafter. A zero
// entry denotes an unmeasured physical width and uses the caller's prior.
struct PairRoundPrices {
    std::vector<double> verify_ms;
    double draft_block_ms = 0.0;
    double draft_depth_ms = 0.0;
};

[[nodiscard]] inline PairRoundPrices parse_pair_round_prices(const Json& json) {
    const auto* rows = json.find("verify_ms");
    const auto* draft = json.find("draft_block_ms");
    const auto* depth = json.find("draft_depth_ms");
    if (!rows || !rows->is_array() || rows->size() == 0U || rows->size() > 2U * kPairLaneSpecSlots ||
        !draft || !depth)
        throw std::invalid_argument("pair round prices: expected verify_ms, draft_block_ms and draft_depth_ms");
    const auto milliseconds = [](const Json& value) {
        if (!value.is_number()) throw std::invalid_argument("pair round prices: expected milliseconds");
        const auto ms = value.as_double();
        if (!std::isfinite(ms) || ms < 0.0) throw std::invalid_argument("pair round prices: invalid milliseconds");
        return ms;
    };
    PairRoundPrices prices;
    prices.draft_block_ms = milliseconds(*draft);
    prices.draft_depth_ms = milliseconds(*depth);
    for (const auto& ms : rows->as_array()) prices.verify_ms.push_back(milliseconds(ms));
    return prices;
}

// Price the same contiguous passes used by the verifier. A frozen measurement
// for a physical row count takes precedence over the linear work prior.
[[nodiscard]] inline double pair_verify_ms(const CycleCost& cost, std::uint32_t live,
                                           std::uint32_t physical_rows, std::uint32_t depth) {
    if (depth >= physical_rows) throw std::invalid_argument("pair round prices: window exceeds a verify pass");
    const auto rows_per_lane = depth + 1U;
    const auto lanes_per_pass = physical_rows / rows_per_lane;
    const auto pass_ms = [&](std::uint32_t lanes) {
        const auto rows = lanes * rows_per_lane;
        if (rows <= cost.measured_verify_ms.size()) {
            const auto measured = cost.measured_verify_ms[rows - 1U];
            if (std::isfinite(measured) && measured > 0.0) return measured;
        }
        return cost.fixed_ms + cost.row_ms * rows + cost.lane_ms * lanes;
    };
    const auto tail = live % lanes_per_pass;
    const auto full = live / lanes_per_pass;
    return (full == 0U ? 0.0 : full * pass_ms(lanes_per_pass)) + (tail == 0U ? 0.0 : pass_ms(tail));
}

// Buy a packed window only when its forecast rate exceeds the plain pass.
// EXACT reads frozen inputs. The bound never reopens a declined live width.
inline void configure_pair_mixed_rounds(CohortConfig& config, std::uint32_t slots, std::uint32_t physical_rows,
                                        std::uint32_t draft_batch_lanes, double draft_batch_ms,
                                        double draft_depth_ms, std::uint32_t max_live) {
    if (slots == 0U || physical_rows == 0U || draft_batch_lanes == 0U)
        throw std::invalid_argument("pair round prices: empty geometry");
    const auto budget = pair_round_rows(PairLaneSpec::speculate, slots, physical_rows);
    config.max_draft_by_live.assign(slots, 0U);
    config.round_arms.enabled = false;
    config.verify_first_device_draft = true;
    config.exact_schedule = true;
    for (std::uint32_t live = 1U; live <= slots; ++live) {
        double best_rate = live / pair_verify_ms(config.prior, live, physical_rows, 0U);
        double survival = 1.0, emitted = 1.0;
        const auto draft_passes = (live + draft_batch_lanes - 1U) / draft_batch_lanes;
        const auto cap = std::min({config.max_draft, physical_rows - 1U, budget / live - 1U});
        for (std::uint32_t depth = 1U; depth <= cap; ++depth) {
            const auto verify = pair_verify_ms(config.prior, live, physical_rows, depth);
            const auto draft = draft_passes * (draft_batch_ms + draft_depth_ms * depth);
            emitted += (survival *= config.accept_prior);
            const auto rate = emitted * live / (verify + draft);
            if (rate > best_rate) {
                best_rate = rate;
                config.max_draft_by_live[live - 1U] = depth;
            }
        }
    }
    apply_lane_spec_regime(config, max_live);
}

}  // namespace strix::serve
