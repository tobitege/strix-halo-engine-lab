#pragma once
#include <limits>

namespace strix::attn_core::qsa_threshold {

// Select one whole score strip per period. Sampling and bulk scoring partition
// the same tiles, so a successful row calculates each score exactly once.
inline constexpr unsigned strip_blocks = 64U;
inline constexpr unsigned strips_per_period = 16U;
inline constexpr unsigned period = strip_blocks * strips_per_period;
inline constexpr unsigned minimum_blocks = 16384U;
inline constexpr unsigned maximum_blocks = 65536U;
inline constexpr unsigned capacity = 2048U;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_QSA_THRESHOLD_HD __host__ __device__
#else
#define STRIX_QSA_THRESHOLD_HD
#endif

STRIX_QSA_THRESHOLD_HD constexpr unsigned strips(unsigned blocks) {
    return blocks / strip_blocks + (blocks % strip_blocks != 0U);
}

STRIX_QSA_THRESHOLD_HD constexpr unsigned sample_count(unsigned blocks) {
    const unsigned tail = blocks % period;
    return blocks / period * strip_blocks + (tail < strip_blocks ? tail : strip_blocks);
}

STRIX_QSA_THRESHOLD_HD constexpr unsigned sample_block(unsigned index) {
    return index / strip_blocks * period + index % strip_blocks;
}

STRIX_QSA_THRESHOLD_HD constexpr bool sampled_strip(unsigned block) {
    return block % period < strip_blocks;
}

STRIX_QSA_THRESHOLD_HD constexpr unsigned bulk_block(unsigned strip) {
    constexpr unsigned bulk_strips = strips_per_period - 1U;
    return (strip / bulk_strips * strips_per_period + strip % bulk_strips + 1U) * strip_blocks;
}

STRIX_QSA_THRESHOLD_HD constexpr unsigned sample_rank(unsigned blocks, unsigned topk) {
    // Choose the sample quantile corresponding to twice the requested row budget.
    return (2U * topk * sample_count(blocks) + blocks - 1U) / blocks;
}

STRIX_QSA_THRESHOLD_HD constexpr bool accepted(unsigned count, unsigned topk) {
    return count >= topk && count <= capacity;
}

STRIX_QSA_THRESHOLD_HD constexpr bool keep(float score, unsigned key, unsigned prefix) {
    // Equal cutoff keys must survive even if their input slots arrive out of order.
    // Radix3 clears the low bits of the prefix. Comparing the complete key
    // includes the entire cutoff bin without a mask in the scoring epilogue.
    return score > -std::numeric_limits<float>::infinity() && key >= prefix;
}

STRIX_QSA_THRESHOLD_HD constexpr bool admitted(unsigned blocks, unsigned topk) {
    return blocks > minimum_blocks && blocks <= maximum_blocks && topk != 0U && topk <= capacity / 4U &&
        2U * capacity + sample_count(blocks) <= blocks;
}

// Mixed band (identity qsa-threshold-mixed-v1): a slice whose rows straddle the admission band. Every admitted row
// takes the sampled threshold; every other row writes no sample or candidate and is rejected by the cut, so the
// fallback pass scores it densely (the panel scores, same bits) and the selector runs the exact parallel selection
// (or the identity list when its complete blocks fit the budget). The slice bound keeps the selector's bitmap and the
// candidate capacity of the admitted rows.
STRIX_QSA_THRESHOLD_HD constexpr bool mixed_slice_bounds(unsigned max_blocks, unsigned topk) {
    return max_blocks <= maximum_blocks && topk != 0U && topk <= capacity / 4U;
}

#undef STRIX_QSA_THRESHOLD_HD

// Host admission of a mixed slice: in bounds and at least one admitted row (a slice with none keeps the dense route).
template <class Rows>
constexpr bool mixed_slice_admitted(unsigned max_blocks, unsigned topk, const Rows& row_blocks) {
    if (!mixed_slice_bounds(max_blocks, topk)) return false;
    bool any = false;
    for (const unsigned blocks : row_blocks) {
        if (blocks > max_blocks) return false;
        any = any || admitted(blocks, topk);
    }
    return any;
}

} // namespace strix::attn_core::qsa_threshold
