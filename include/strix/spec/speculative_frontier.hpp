#pragma once

#include "strix/exec/draft_graph.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"

#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SPEC_FRONTIER_HD __host__ __device__
#else
#define STRIX_SPEC_FRONTIER_HD
#endif

namespace strix::spec {

struct SpeculativeFrontier {
    exec::ResidentDraftVerifyInput verify{};
    exec::DraftGraphInput context{};
    bool active = false;
};

static_assert(std::is_trivially_copyable_v<SpeculativeFrontier>);

// A fixed-width replay can seed the next proposal from the verified prefix.
// A terminal or malformed reply leaves a legal, zero-delta descriptor for
// the fixed graph tail. The owner discards that tail's proposal.
[[nodiscard]] STRIX_SPEC_FRONTIER_HD constexpr SpeculativeFrontier next_speculative_frontier(
    const exec::ResidentDraftVerifyInput& input, const exec::DraftGraphInput& context,
    const exec::ResidentDraftVerifyOutput& reply, unsigned width, unsigned draft_block) noexcept {
    SpeculativeFrontier next{input, {context.taps, input.frontier, 0U, input.frontier, input.anchor, true}};
    const auto room = exec::resident_draft_verify_room(input);
    if (!context.taps || context.frontier != input.frontier || context.anchor != input.anchor ||
        width < 2U || width > exec::kResidentDraftVerifyRows || width > draft_block ||
        width > room || input.lease.pass == UINT64_MAX || !session::resident_verify_can_commit(
            reply, input.lease, input.frontier, reply.keep) || reply.stop ||
        reply.status != exec::ResidentDraftVerifyStatus::decided || reply.keep == 0U || reply.keep > width ||
        reply.proposed >= width || reply.accepted > reply.proposed || reply.accepted > reply.keep ||
        reply.keep > reply.accepted + 1U)
        return next;

    const auto frontier = input.frontier + reply.keep;
    if (draft_block > input.context - frontier) return next;
    const auto recent = input.window != 0U && frontier >= input.window ? frontier - (input.window - 1U) : 0U;
    const auto begin = recent > input.frontier ? recent : input.frontier;
    next.verify.lease.pass += 1U;
    next.verify.frontier = frontier;
    next.verify.anchor = reply.ids[reply.keep - 1U];
    next.verify.remaining = width;
    next.verify.tap_frontier = frontier;
    next.context = {context.taps, begin, frontier - begin, frontier, next.verify.anchor, true};
    next.active = true;
    return next;
}

[[nodiscard]] constexpr bool matches_speculative_frontier(const SpeculativeFrontier& next,
    const exec::ResidentDraftVerifyInput& input, unsigned width) noexcept {
    if (!next.active || width < 2U || width > exec::kResidentDraftVerifyRows ||
        !exec::same_resident_pass(next.verify.lease, input.lease) ||
        next.verify.frontier != input.frontier || next.verify.anchor != input.anchor ||
        next.verify.rng_key != input.rng_key || next.verify.tap_frontier != input.tap_frontier ||
        next.verify.context != input.context || next.verify.window != input.window ||
        next.verify.remaining != width || width > exec::resident_draft_verify_room(input) ||
        next.verify.stop_count != input.stop_count) return false;
    for (unsigned i = 0U; i < input.stop_count; ++i)
        if (next.verify.stops.ids[i] != input.stops.ids[i]) return false;
    return true;
}

}  // namespace strix::spec

#undef STRIX_SPEC_FRONTIER_HD
