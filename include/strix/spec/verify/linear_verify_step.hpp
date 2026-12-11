#pragma once

#include "strix/exec/descriptor.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::session {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_LINEAR_VERIFY_HD __host__ __device__
#else
#define STRIX_LINEAR_VERIFY_HD
#endif

// Row convention of a linear (chain) verify window. Both conventions chain row i to parent i - 1 at
// position first + i; they differ in what a row may see in-step and in how its state write lands.
enum class LinearVerifyRows : std::uint8_t {
    // Each row sees only the rows before it (ancestors exclusive of itself) and its state write is
    // staged until acceptance (step_valid | step_pending_state). The draft-verify runner's window.
    exclusive_pending,
    // Each row sees itself and the rows before it (ancestors inclusive of itself) and is a plain valid
    // row (step_valid). A consumer that resolves the current row's own K/V through the in-step
    // ancestor mask (decode_state_rows.hpp pending_row) needs this convention.
    inclusive_valid,
};

struct LinearVerifyWindow {
    std::uint32_t width;           // Program rows, including masked padding rows.
    std::uint32_t first_position;  // Absolute position of row 0.
    std::uint32_t slot;            // StateTable session lane of every row.
    std::uint32_t step;            // Header step word.
    LinearVerifyRows rows;
};

// The host builder and resident preparation write identical ABI rows.
[[nodiscard]] STRIX_LINEAR_VERIFY_HD constexpr exec::StepRow linear_verify_row(
    const LinearVerifyWindow& window, std::uint32_t i, std::uint32_t id) noexcept {
    const bool inclusive = window.rows == LinearVerifyRows::inclusive_valid;
    const auto bit = std::uint32_t{1} << i;
    return {id, window.first_position + i, window.slot, i ? i - 1U : exec::kStepNoParent,
            inclusive ? (bit - 1U) | bit : bit - 1U,
            inclusive ? exec::step_valid : exec::step_valid | exec::step_pending_state, 0U, 0U};
}

// Positions of both attention windows are absolute. The reader binds the
// logical-to-physical KV map for this lease. For draft, keys from the draft
// block are bidirectional. Verify receives a causal key limit for each row.
struct ResidentVerifyMetadata {
    exec::ResidentDraftVerifyLease lease;
    exec::StepBlock step{};
    std::uint32_t tap_first = 0, tap_end = 0;
    std::uint32_t draft_key_first = 0, draft_key_end = 0;
    std::uint32_t verify_key_first = 0;
    std::uint32_t verify_key_limits[exec::kResidentDraftVerifyRows]{};
};

STRIX_LINEAR_VERIFY_HD constexpr void clear_resident_verify(ResidentVerifyMetadata& out) noexcept {
    // Clear the destination in place. Copying a value-initialized descriptor can
    // stage its unaligned header in private memory on device.
    out.lease = {};
    out.step.h = {};
    for (auto& row : out.step.row) row = {};
    out.tap_first = out.tap_end = 0U;
    out.draft_key_first = out.draft_key_end = out.verify_key_first = 0U;
    for (auto& limit : out.verify_key_limits) limit = 0U;
}

template <class ProposalAt>
[[nodiscard]] STRIX_LINEAR_VERIFY_HD constexpr bool prepare_resident_verify_from(
    const exec::ResidentDraftVerifyInput& input, std::uint32_t width, std::uint32_t draft_block,
    std::uint32_t count, LinearVerifyRows convention, ResidentVerifyMetadata& out, ProposalAt proposal_at) noexcept {
    clear_resident_verify(out);
    const auto room = exec::resident_draft_verify_room(input);
    if ((width != 1U && width != 2U && width != 4U && width != 8U) ||
        count >= width || count >= room ||
        draft_block == 0U || draft_block > input.context - input.frontier ||
        (count != 0U && count >= draft_block) ||
        (convention != LinearVerifyRows::exclusive_pending && convention != LinearVerifyRows::inclusive_valid))
        return false;
    for (std::uint32_t i = 0; i < count; ++i)
        if (proposal_at(i) == exec::kStepNoParent) return false;

    const LinearVerifyWindow window{width, input.frontier, input.lease.slot,
                                    static_cast<std::uint32_t>(input.lease.pass), convention};
    const auto anchor_limit = input.frontier + 1U;
    const auto verify_limit = input.frontier + static_cast<std::uint32_t>(convention == LinearVerifyRows::inclusive_valid);
    out.lease = input.lease;
    out.tap_first = input.tap_frontier;
    out.tap_end = input.frontier;
    out.draft_key_first = input.window != 0U && input.window < anchor_limit ? anchor_limit - input.window : 0U;
    out.draft_key_end = input.frontier + draft_block;
    out.verify_key_first = input.window != 0U && input.window < verify_limit ? verify_limit - input.window : 0U;
    out.step.h.rows = width;
    out.step.h.step = window.step;
    out.step.h.valid_mask = (std::uint32_t{1} << (count + 1U)) - 1U;
    for (std::uint32_t i = 0; i <= count; ++i) {
        out.step.row[i] = linear_verify_row(window, i, i == 0U ? input.anchor : proposal_at(i - 1U));
        out.verify_key_limits[i] = verify_limit + i - out.verify_key_first;
    }
    return true;
}

[[nodiscard]] STRIX_LINEAR_VERIFY_HD constexpr bool prepare_resident_verify(
    const exec::ResidentDraftVerifyInput& input, std::uint32_t width, std::uint32_t draft_block,
    const std::uint32_t* proposals, std::uint32_t count, LinearVerifyRows convention,
    ResidentVerifyMetadata& out) noexcept {
    if (count != 0U && !proposals) {
        clear_resident_verify(out);
        return false;
    }
    return prepare_resident_verify_from(input, width, draft_block, count, convention, out,
                                        [proposals](std::uint32_t row) { return proposals[row]; });
}

// One linear verify descriptor: ids.size() valid rows, then masked padding up to the program width.
// The caller owns its model limits (token range, context, admitted widths); this builder only refuses
// a window the descriptor cannot express.
[[nodiscard]] constexpr exec::StepBlock linear_verify_step(const LinearVerifyWindow& window,
                                                           std::span<const std::uint32_t> ids) {
    const auto valid = ids.size();
    if (valid == 0U || valid > window.width || window.width > exec::kStepMaskRows ||
        window.first_position > std::numeric_limits<std::uint32_t>::max() - (valid - 1U))
        throw std::invalid_argument("linear verify window exceeds its width or position room");
    exec::StepBlock step{};
    step.h.rows = window.width;
    step.h.step = window.step;
    for (std::uint32_t i = 0; i < valid; ++i) {
        step.row[i] = linear_verify_row(window, i, ids[i]);
        step.h.valid_mask |= std::uint32_t{1} << i;
    }
    return step;
}

#undef STRIX_LINEAR_VERIFY_HD

}  // namespace strix::session
