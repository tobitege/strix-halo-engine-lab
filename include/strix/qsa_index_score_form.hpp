#pragma once
// Arithmetic and schedule forms of the BF16 WMMA QSA index scorer (src/attn_core/sparse_block_indexer_wmma.hpp).
// Backend-neutral: the HIP body binds these as template traits; the host resolver and tests read the same values.

namespace strix::attn_core::qsa_index_score {

// k16_sum (identity idxscore16): every K16 panel is one WMMA with a zero C operand and the eight FP32 panels of a head
// are added in ascending K order; then ReLU per head and the ascending FP32 head sum.
// chained (identity idxscore16c-v1, FAST/TURBO candidate): the head's running sum is the C operand of the next K16
// WMMA. The accumulator folds C into the instruction's internal sum, so the bits differ from k16_sum.
enum class Accumulate : unsigned char { k16_sum, chained };

// single (incumbent): one 16-row query panel per CTA; one head's eight A fragments are read from LDS per head.
// paired: one CTA owns two panels of the same group and reuses each wave's 16-key B fragments (one 64-key strip per
// CTA) for both, halving the pooled-key reads; the A fragments of head h + 1 are read from LDS while head h issues
// (ping-pong registers, no copies). Products, the K16 order, the per-head ReLU and the head order are unchanged, so
// a schedule never changes the bits of its Accumulate form.
enum class Schedule : unsigned char { single, paired };

struct Form {
    Schedule schedule = Schedule::single;
    Accumulate accumulate = Accumulate::k16_sum;
};

inline constexpr unsigned panel_rows = 16U;

// Query panels one CTA owns. A paired schedule needs an even panel count per group; otherwise it keeps one panel
// (the A-fragment ping-pong still applies).
constexpr unsigned panels_per_cta(unsigned rows, Schedule schedule) {
    return schedule == Schedule::paired && rows % (2U * panel_rows) == 0U ? 2U : 1U;
}
constexpr unsigned rows_per_cta(unsigned rows, Schedule schedule) { return panels_per_cta(rows, schedule) * panel_rows; }
constexpr unsigned ctas_per_group(unsigned rows, Schedule schedule) { return rows / rows_per_cta(rows, schedule); }

// The resolved form of one launch: chained comes from the governed prefill option (kPrefillIndexScoreChain), paired
// from the EXACT schedule switch (STRIX_QSA_INDEX_PAIRED).
constexpr Form resolve(bool chained, bool paired) {
    return Form{paired ? Schedule::paired : Schedule::single, chained ? Accumulate::chained : Accumulate::k16_sum};
}

} // namespace strix::attn_core::qsa_index_score
