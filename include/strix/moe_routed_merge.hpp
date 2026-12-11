#pragma once
// Routed MoE top-k merge contract (backend-neutral): the K-quant prompt merge's arithmetic, shared by its standalone
// kernel and by the fused HC inject prologue (src/core/lowprec_hip/hc_inject_norm.inc, Qpf2kRoutedMergeRows).
//
// routed[r][c] = BF16(sum over k ascending of w[r][k] * slot[r][k][c]), an FP32 fused multiply-add chain from 0 per
// element; the slot is FP32 or a BF16 route word widened exactly. Every element's chain is independent, so the order in
// which a kernel visits (k, element) pairs never changes a bit as long as each element sees k ascending.
// Zeroing forms (H32 experts or BF16 route slots): a row whose envelope status (or the CSR summary) reports an error
// stores zeros, and an element pair with a non-finite sum stores zeros and reports projection_nonfinite. Other forms
// report the status and keep the computed values.
#include <cstdint>

namespace strix::moe_merge {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_MERGE_HD __host__ __device__
#else
#define STRIX_MOE_MERGE_HD
#endif

inline constexpr std::uint32_t projection_nonfinite = 8U; // envelope status bit (same value as the envelope's)
inline constexpr unsigned status_words_per_row = 64U;     // row r's status word at status + 64 r

// BF16 bits of one merged FP32 value: round to nearest even; an all-ones exponent keeps its upper half and marks a
// NaN whose dropped half is nonzero (bit 6), so a NaN never becomes an infinity.
STRIX_MOE_MERGE_HD constexpr std::uint32_t merge_bf16_bits(std::uint32_t u) {
    if ((u & 0x7f800000U) == 0x7f800000U) return (u >> 16U) | ((u & 0xffffU) != 0U ? 0x40U : 0U);
    return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
}

// Rows and pairs that store zeros: H32 experts or BF16 route slots.
STRIX_MOE_MERGE_HD constexpr bool zeroing_form(bool h32, bool bf16_slots) { return h32 || bf16_slots; }

// The fused HC prologue reads every routed slot of its rows once; the MoE pass must therefore have left all of them
// in its scratch (one pass over the inject rows, or the inject launched per pass on the pass's rows).
constexpr bool fused_inject_admitted(std::uint32_t pass_rows, std::uint32_t inject_rows, std::uint32_t top_k,
    std::uint32_t hidden) {
    return top_k != 0U && hidden % 256U == 0U && inject_rows != 0U && inject_rows <= pass_rows;
}

#undef STRIX_MOE_MERGE_HD

} // namespace strix::moe_merge
