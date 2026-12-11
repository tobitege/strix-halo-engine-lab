#pragma once

#include "strix/exec/draft_graph.hpp"

#include <limits>
#include <span>
#include <vector>

namespace strix::spec {

struct RoundFrontier {
    std::uint64_t lease = 0U;
    std::uint32_t position = 0U;
    std::uint32_t anchor = 0U;
    std::uint32_t depth = 0U;
    bool ready = false;

    bool operator==(const RoundFrontier&) const = default;
};

struct RoundDraftTake {
    RoundFrontier expected;
    std::uint32_t index = 0U;
    bool use_prepared = false;
};

// A wider generated block can supply a smaller, contiguous verify prefix.
[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool matches_round_draft(const RoundFrontier& available, const RoundFrontier& expected,
                                   std::uint32_t depth) noexcept {
    return available.ready && expected.lease == available.lease && expected.position == available.position &&
           expected.anchor == available.anchor && depth != 0U && depth <= expected.depth && depth <= available.depth;
}

// A wide take addresses either the previous lane's prepared block or the
// current round's compact foreground buffer. The indices are independent.
[[nodiscard]] constexpr RoundDraftTake take_wide_round_draft(const RoundFrontier& grant,
    const RoundFrontier& prepared, unsigned prepared_index, unsigned foreground_index) noexcept {
    const bool reuse = matches_round_draft(prepared, grant, grant.depth);
    return {grant, reuse ? prepared_index : foreground_index, reuse};
}

struct RoundDraftSeed {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
    unsigned tap_limit;
    unsigned row;
    unsigned width;
    unsigned window;
    unsigned slot = 0U;
};

struct RoundDraftNext {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
    unsigned slot = 0U;
};

// Host-fed chaining matches by slot and exact grant depth, independent of lane order.
// The slot index belongs to the single pending successor. Consuming a lane
// removes its entry so only unused or failed frontiers are reset afterwards.
template <class Lane, class Reuse, class Reset>
void reconcile_host_round_drafts(std::span<const Lane> lanes, std::span<const Lane> prior_lanes,
    std::span<const RoundDraftNext> prepared, std::span<std::uint32_t> by_slot,
    std::vector<std::size_t>& foreground, Reuse reuse, Reset reset) {
    constexpr auto missing = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto& prior = by_slot[lane.slot];
        const RoundFrontier expected{lane.sequence, lane.position, lane.anchor, lane.count, true};
        if (prior != missing && !lane.sampler && prior_lanes[prior].taps.data() == lane.taps.data() &&
            prepared[prior].slot == lane.slot && prepared[prior].frontier == expected && reuse(i, prior)) {
            prior = missing;
        } else {
            foreground.push_back(i);
        }
    }
    for (const auto& prior : prior_lanes)
        if (by_slot[prior.slot] != missing) reset(prior.slot);
}

[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr RoundDraftNext advance_round_draft(
    const RoundDraftSeed& seed, unsigned keep, unsigned anchor, bool stopped, unsigned vocabulary) noexcept {
    RoundDraftNext next{seed.context, seed.frontier, seed.slot};
    next.frontier.ready = false;
    next.context.tap_rows = 0U;
    if (stopped || keep == 0U || keep > seed.width || anchor >= vocabulary ||
        seed.context.frontier > seed.tap_limit || keep > seed.tap_limit - seed.context.frontier)
        return next;

    next.context.tap_begin = seed.context.frontier;
    next.context.tap_rows = keep;
    next.context.frontier += keep;
    next.context.anchor = anchor;
    next.frontier.position = next.context.frontier;
    next.frontier.anchor = anchor;
    next.frontier.ready = true;
    return next;
}

}  // namespace strix::spec
