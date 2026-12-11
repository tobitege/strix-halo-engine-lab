#pragma once

#include <cstdint>

#include "attn_core/select_index_shape.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SCORE_HD __host__ __device__
#else
#define STRIX_SCORE_HD
#endif

namespace strix::attn_core::relu_interval {

// The ReLU index shape of the described models (attn_core/select_index_shape.hpp).
inline constexpr unsigned dimensions = select_index::relu.dim;
inline constexpr unsigned heads = select_index::relu.heads;
inline constexpr unsigned words = dimensions / 4;

struct Vector {
    std::uint32_t codes[words];
    float scale;
    float maximum;
    float absolute_sum;
    float residual_sum;
};

struct Range {
    float lower;
    float upper;
};

// The integer dot is exact. For each head the input conversion error is bounded
// by |r_q|_1 |k|_inf + |q_packed|_inf |r_k|_1. The power-of-two scale, rounded
// and clamped symmetrically, never gives a packed magnitude above
// |q|_inf + scale/2. The magnitude allowance covers metadata rounding,
// the FP32 products/tree, and the ordered four-head sum and division.
STRIX_SCORE_HD inline Range dot(int integer_dot, const Vector& q, const Vector& k) {
    const float value = static_cast<float>(integer_dot) * q.scale * k.scale;
    const float error = q.residual_sum * k.maximum + (q.maximum + 0.5F * q.scale) * k.residual_sum;
    const float radius = error * (1.0F + 0x1p-15F) + q.absolute_sum * k.maximum * 0x1p-15F + 0x1p-110F;
    return {value > radius ? value - radius : 0.0F, value > -radius ? value + radius : 0.0F};
}

// Nonnegative BF16 endpoints can be compared as integers. Equality is always
// rescored, including at zero and when bounds overlap a tie.
STRIX_SCORE_HD inline constexpr std::uint32_t pack(std::uint32_t lower, std::uint32_t upper) {
    return (lower >> 16U) | ((upper + 0xffffU) & 0xffff0000U);
}
STRIX_SCORE_HD inline constexpr unsigned lower(std::uint32_t interval) { return interval & 0xffffU; }
STRIX_SCORE_HD inline constexpr unsigned upper(std::uint32_t interval) { return interval >> 16U; }
STRIX_SCORE_HD inline constexpr bool rescore(std::uint32_t interval, unsigned cutoff) {
    return upper(interval) >= cutoff;
}

} // namespace strix::attn_core::relu_interval

#undef STRIX_SCORE_HD
