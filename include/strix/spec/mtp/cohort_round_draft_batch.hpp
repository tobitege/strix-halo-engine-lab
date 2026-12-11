#pragma once
// Served cohort draft round: step k of every open lane's MTP chain as ONE multi-row launch.
//
// The shared multi-request decoder (serve::CohortSession over the HIP MTP cohort backend) asks the backend for one
// draft round over all of its live lanes (propose_round). Without this lever each lane ran its own one-token chain
// on its own stream: every draft step of every lane read the draft layer and the draft head again. The multi-session
// draft batch (HipMtpRuntime::draft_batch_*) already runs step k of several open chains as one forward with
// per-row positions, caches, workspaces and head replies, and every row's results equal its own chain bit for bit.
// This lever lets the served round ask for that batch whenever two or more lanes draft, and the private batch route's
// cohort cycles (CLI lockstep cohort, HTTP --serve-route private, joint cycles) ask through the same rule.
//
// The batch's row contract preserves the per-lane proposals and proposal state. A member the batch cannot run (sampled
// drafts, another kernel branch, an owner with other weights) declines and drafts alone, as before.
//
// Default ON (measured: Qwen4 Q4_K TURBO served cohort on one node, same tokens in every run, C4 +9.9 %, C8 +5.1 %);
// STRIX_COHORT_DRAFT_BATCH=0 keeps per-lane chains. STRIX_MTP_DRAFT_BATCH set to 0 or 1 still decides every route's
// batch, this one included. Host-only header (no HIP), for engines and host tests.

#include "strix/lever.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::spec {

inline constexpr lever::Decl cohort_round_draft_batch_lever{
    "cohort-round-draft-batch", "STRIX_COHORT_DRAFT_BATCH", lever::Exactness::bitwise, true, {}, {},
    "served cohort A/B, Qwen4 Q4_K TURBO, one node: C4 89.2 -> 98.1, C8 124.0 -> 130.3 tok/s, same tokens"};

// The choice for a raw switch value (nullptr or empty: automatic, which is ON).
[[nodiscard]] inline lever::Choice cohort_round_draft_batch_choice(const char* value) {
    return lever::select(cohort_round_draft_batch_lever, lever::Inputs{}, value);
}

// Process choice: read once through the envcfg registry (--print-effective-config lists it); restart to change.
[[nodiscard]] inline bool cohort_round_draft_batch() {
    static const lever::Choice choice = lever::select(cohort_round_draft_batch_lever, lever::Inputs{});
    return choice.on;
}

// Whether a served draft round of `drafting` open lanes asks for the multi-session batch: two or more lanes, and either
// the lever or the binding's own full-round request (the lane-speculation opt-in) is on.
[[nodiscard]] constexpr bool cohort_round_prefers_draft_batch(bool lever_on, bool full_round, std::size_t drafting) noexcept {
    return drafting >= 2U && (lever_on || full_round);
}

// Split only when the chosen route requested a batch. Keep the existing
// full-round policy and all explicit batch-off overrides.
[[nodiscard]] constexpr bool cohort_split_draft_batches(bool full_round, bool split_on, bool batch_on,
                                                         std::size_t drafting, unsigned capacity) noexcept {
    return (full_round || split_on) && batch_on && drafting > capacity;
}

// STRIX_MTP_DRAFT_BATCH_SPLIT: a requested batch above the head's row capacity runs as balanced physical batches.
// Default ON. Without it, a served round in the incumbent regime (no measured regime costs, the shipped default)
// asked for one batch of every drafting lane; above 8 lanes the batch declined on capacity and each lane drafted
// alone (16 lanes: 16 chains, each reading the draft layer and head). Split: ceil(n / 8) batches, 16 lanes -> 2.
// Each row equals its own chain bit for bit (the batch's row contract), so tokens are unchanged. 0 keeps the
// incumbent: per-lane chains above capacity outside full rounds.
[[nodiscard]] inline bool mtp_draft_batch_split() {
    static const bool enabled = envcfg::flag("STRIX_MTP_DRAFT_BATCH_SPLIT", true);
    return enabled;
}

// STRIX_MTP_DRAFT_BATCH_WIDE: one multi-session draft batch may hold up to the draft head's batch capacity
// (HipMtpDraftHead::max_batch) instead of one launch strip. Default OFF: the incumbent schedule (at most one strip per
// batch, larger rounds split into balanced batches by STRIX_MTP_DRAFT_BATCH_SPLIT) stays until the device identity
// check of the wide batch is recorded (STRIX_MTP_DRAFT_BATCH_VERIFY over 9..64 members). ON: the draft body runs
// step k as consecutive strips on the batch stream and the head takes all members in one launch_rows call. Every row
// keeps its own chain's arithmetic (the batch's row contract), so proposals are unchanged either way.
[[nodiscard]] inline bool mtp_draft_batch_wide() {
    static const bool enabled = envcfg::flag("STRIX_MTP_DRAFT_BATCH_WIDE", false);
    return enabled;
}

// Members one draft batch admits: one launch strip, or the head's batch capacity when the wide batch is on.
[[nodiscard]] constexpr unsigned mtp_draft_batch_capacity(bool wide, unsigned strip_rows, unsigned head_rows) noexcept {
    return wide && head_rows > strip_rows ? head_rows : strip_rows;
}

// The private batch route's cohort cycles (hip_mtp_greedy_cohort_cycle: the CLI lockstep cohort, and the lockstep and
// joint cycles of the HTTP private route) draft their sessions through the same multi-session batch under the same
// lever. They carry no full-round request of their own, so the lever alone decides (two or more sessions).
[[nodiscard]] constexpr bool cohort_cycle_prefers_draft_batch(bool lever_on, std::size_t drafting) noexcept {
    return cohort_round_prefers_draft_batch(lever_on, false, drafting);
}

// Q8_0 draft head batch: the shared rows launch reads rows [0, shared) once for every joined member but has no
// per-member stage gate, so only members whose device cut is NOT armed join it; a member with an armed cut keeps its
// own gated one-token launch over all of its rows (a member already halted on the GPU never gets logits rewritten).
// Fills joined[t] and returns the number of joined members (joined.size() >= armed.size()).
[[nodiscard]] constexpr std::size_t draft_q8_shared_members(std::span<const bool> armed, std::span<bool> joined) noexcept {
    std::size_t count = 0;
    for (std::size_t t = 0; t < armed.size(); ++t) {
        joined[t] = !armed[t];
        count += joined[t] ? 1U : 0U;
    }
    return count;
}

// First row a member's own one-token launch starts at: past the shared prefix only when it joined a shared launch
// that ran.
[[nodiscard]] constexpr std::uint32_t draft_q8_member_first_row(bool together, bool joined, std::uint32_t shared) noexcept {
    return together && joined ? shared : 0U;
}

}  // namespace strix::spec
