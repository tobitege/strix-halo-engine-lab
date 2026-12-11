#pragma once
// Rows LM head form selection (backend-neutral plan; the kernel bodies live in each backend's head launcher).
//
// A rows head launch computes `rows` logit rows from one pass over the head weights. Three forms keep every logit's
// R1 leaf, lane-tree and local-tree DAG, so they are interchangeable bit for bit:
//   staged       the rows' BF16 inputs are copied once per block into shared memory (rows * hidden * 2 bytes);
//   window_pieces  the piece runs as pieces of at most one window of rows on the staged lean rows body (two logits
//                  per wave); each window piece fits the shared-memory budget, the weights are read once per piece;
//   unstaged       the plain rows body reading every BF16 input element from global memory, one value tree each.
// A cohort piece whose staged copy does not fit used to fall to `unstaged` (eight scalar input loads per row per chunk,
// 256 VGPRs with spills). Measured on gfx1151, 16 rows of a 248320 x 2048 Q8_0 head (k-cohgraph t1, no-model bench,
// every logit equal to R1): unstaged 8.13 ms, two 8-row staged lean pieces 5.10 ms, one 16-row direct lean piece
// 17.2 ms (256 VGPRs, 25 spills, input rows re-read from cache). Cohort pieces that cannot stage take window_pieces;
// windows keep their measured forms.
//   window_halves  a cohort piece of exactly two windows runs as ONE lean launch that stages both windows (needs the
//                  device's per-block shared memory, queried at run time) and streams each vocabulary row twice in a
//                  row, once per window, from cache: the head is read from memory once instead of once per window.
//                  Per row the body is the window piece's body, so the logits are the window pieces' bits.
//                  Measured on gfx1151 (16 x 248320 x 2048 Q8_0, no-model, every logit equal to R1): two window
//                  pieces 5.05 ms, window halves 4.25 ms. The backend enables it by default (halves_enabled).
//   window_quarters  a cohort piece of 17..32 rows (up to four windows) runs as ONE lean launch that reads each
//                  vocabulary row from memory once. Four windows of BF16 rows do not fit a block's shared memory, so
//                  the block restages one pair of windows per vocabulary group and runs the window piece's body on
//                  each window; per row the leaf, lane-tree and local-tree DAG is the window piece's, so the logits
//                  are the window pieces' bits. A last window with fewer rows stores only its live rows. One launch
//                  covers at most 32 rows: a cohort head of 33..64 rows is two launches (32 + the rest), so it reads
//                  the head twice. Opt-in (one_pass_enabled) until a device receipt: unmeasured.
// A8 WMMA cohort head (lm_head_cohort_a8_wmma_admitted): FAST / TURBO only, a different numerical identity. A cohort
// of 17..128 rows runs on the shared dense Q8_0 x A8 integer tile family in launches of up to 64 rows (one read of the
// head per launch); every row of the cohort takes it, so a row's bits do not depend on its place in the cohort or on
// the tile and padding rows of its launch. They do depend on the cohort size: 16 rows or fewer keep the float pieces,
// so the CLI (no cohort) and a served cohort of 17 rows or more give different logits for the same request. The
// regime of the lever is "cohort head rows >= 17" and its quality gate must run in that regime.
#include <cstdint>

namespace strix {

enum class LmHeadRowsForm : std::uint8_t { staged, window_pieces, unstaged, window_halves, window_quarters };

struct LmHeadRowsFormQuery {
    std::uint32_t rows = 0;        // rows of this launch (one piece)
    std::uint32_t hidden = 0;      // input width
    std::uint64_t lds_limit = 0;   // backend shared-memory budget for the staged copy, bytes
    std::uint32_t window_rows = 8; // rows of one verify window; larger pieces are cohort pieces
    std::uint32_t cohort_piece_rows = 16;
    bool q8 = true;                // the lean body decodes Q8_0 only (no Q6P / IU4 copy selected)
    bool wide_override = false;    // an explicit wide-rows site choice keeps its form
    bool window_pieces_enabled = true;
    std::uint64_t device_lds = 0;  // per-block shared memory of the device (0 = unknown: no window_halves)
    bool halves_enabled = false;   // window_halves admitted (the backend lever, default on)
    bool one_pass_enabled = false; // window_quarters admitted (the backend lever, default off)
};

inline constexpr std::uint32_t lm_head_one_pass_windows = 4U;

[[nodiscard]] constexpr std::uint64_t lm_head_rows_staged_bytes(std::uint32_t rows, std::uint32_t hidden) {
    return static_cast<std::uint64_t>(rows) * hidden * 2U;
}

// window_quarters: only where a cohort piece cannot stage (so no staged piece changes form), a window piece stages
// within the budget and a pair of windows fits the device's per-block shared memory.
[[nodiscard]] constexpr bool lm_head_one_pass_admitted(const LmHeadRowsFormQuery& q) {
    return q.one_pass_enabled && q.window_pieces_enabled && !q.wide_override && q.q8 && q.window_rows != 0U &&
        q.cohort_piece_rows == 2U * q.window_rows && q.hidden != 0U && q.hidden % 256U == 0U &&
        q.rows > q.cohort_piece_rows && q.rows <= lm_head_one_pass_windows * q.window_rows &&
        lm_head_rows_staged_bytes(q.cohort_piece_rows, q.hidden) > q.lds_limit &&
        lm_head_rows_staged_bytes(q.window_rows, q.hidden) <= q.lds_limit &&
        lm_head_rows_staged_bytes(2U * q.window_rows, q.hidden) <= q.device_lds;
}

[[nodiscard]] constexpr LmHeadRowsForm lm_head_rows_form(const LmHeadRowsFormQuery& q) {
    if (lm_head_one_pass_admitted(q)) return LmHeadRowsForm::window_quarters;
    if (q.rows > 4U && lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.lds_limit) return LmHeadRowsForm::staged;
    if (q.window_pieces_enabled && !q.wide_override && q.q8 && q.rows > q.window_rows && q.rows <= q.cohort_piece_rows &&
        q.hidden != 0U && q.hidden % 256U == 0U && lm_head_rows_staged_bytes(q.window_rows, q.hidden) <= q.lds_limit) {
        if (q.halves_enabled && q.rows == 2U * q.window_rows && lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.device_lds)
            return LmHeadRowsForm::window_halves;
        return LmHeadRowsForm::window_pieces;
    }
    return LmHeadRowsForm::unstaged;
}

// Rows per cohort head piece. A registered low-bit head copy (IU4 Q4 g64) is read only by the pieces of at most one
// window of rows, so cohort pieces shrink to one window while it exists: every row of every request then reads the
// same head whatever the cohort size, and per-request ids stay independent of co-scheduled requests.
[[nodiscard]] constexpr std::uint32_t lm_head_cohort_piece_rows(bool low_bit_head_copy, std::uint32_t window_rows = 8U,
                                                                std::uint32_t cohort_piece_rows = 16U) {
    return low_bit_head_copy ? window_rows : cohort_piece_rows;
}

// Rows of the next cohort head piece when `q.rows` rows remain: one window_quarters piece of up to four windows while
// more than one cohort piece remains and the form admits it, else the incumbent piece.
[[nodiscard]] constexpr std::uint32_t lm_head_next_piece_rows(LmHeadRowsFormQuery q, bool low_bit_head_copy) {
    const auto piece = lm_head_cohort_piece_rows(low_bit_head_copy, q.window_rows, q.cohort_piece_rows);
    const auto remaining = q.rows;
    if (!low_bit_head_copy && remaining > q.cohort_piece_rows) {
        const auto wide = lm_head_one_pass_windows * q.window_rows;
        q.rows = remaining < wide ? remaining : wide;
        if (lm_head_one_pass_admitted(q)) return q.rows;
    }
    return remaining < piece ? remaining : piece;
}

// A8 WMMA cohort head. `enabled` is the backend lever, `tier_admits` the run's resolved FAST / TURBO product tier
// (HipLauncherCatalogConfig::product_tier_fast through HipLmHeadLauncherConfig::cohort_rows_a8_wmma; EXACT and
// quality never set it), agreed by every member of a cohort. A registered low-bit head copy keeps its own route; the dense A8 tile needs
// whole 64-feature block pairs and dword-aligned Q8_0 rows.
inline constexpr std::uint32_t lm_head_cohort_a8_min_rows = 17U, lm_head_cohort_a8_launch_rows = 64U;
[[nodiscard]] constexpr bool lm_head_cohort_a8_wmma_admitted(std::uint32_t rows, std::uint32_t hidden, bool enabled,
    bool tier_admits, bool low_bit_head_copy, bool weights_dword_aligned, std::uint32_t max_rows = 128U,
    std::uint32_t max_hidden = 8192U) {
    return enabled && tier_admits && !low_bit_head_copy && weights_dword_aligned && rows >= lm_head_cohort_a8_min_rows &&
        rows <= max_rows && hidden != 0U && hidden % 64U == 0U && hidden <= max_hidden;
}
// Tile rows of an A8 launch of `rows` live rows (1..64): the next multiple of 16; the rows past the live ones repeat
// the last live row and are never stored.
[[nodiscard]] constexpr std::uint32_t lm_head_cohort_a8_tile_rows(std::uint32_t rows) {
    return (rows + 15U) / 16U * 16U;
}

}  // namespace strix
