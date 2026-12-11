#pragma once

#include "flash_tile.hpp"

namespace strix::attn_core::dense {

// K as operand A and Q as B. Each half-wave takes its own eight keys
// in increasing order for the query at lane % 16.
__device__ __forceinline__ void lane_score_order(tile::Acc scores, unsigned half, float (&out)[8]) {
#pragma unroll
    for (unsigned j = 0U; j < 4U; ++j) {
        const float other = __shfl_xor(half == 0U ? scores[4U + j] : scores[j], 16, 32);
        out[2U * j] = 0.0F + (half == 0U ? scores[j] : other);
        out[2U * j + 1U] = 0.0F + (half == 0U ? other : scores[4U + j]);
    }
}

template <tile::Operand O>
__device__ __forceinline__ tile::Frag lane_probability_fragment(const float (&own)[8], unsigned half, float& sum) {
    std::uint16_t ours[8];
    std::uint32_t theirs[4];
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i) ours[i] = tile::to_operand<O>(own[i]);
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i)
        theirs[i] = static_cast<std::uint32_t>(__shfl_xor(
            static_cast<int>(std::uint32_t{ours[2U * i]} | (std::uint32_t{ours[2U * i + 1U]} << 16U)), 16, 32));
    tile::Frag probability;
#pragma unroll
    for (unsigned j = 0U; j < 16U; ++j) {
        const unsigned i = j % 8U;
        const auto p = j / 8U == half
            ? ours[i] : static_cast<std::uint16_t>(theirs[i / 2U] >> (16U * (i % 2U)));
        sum += tile::operand_value<O>(p);
        probability[j] = p;
    }
    return probability;
}

// Transpose an eight-component piece of one V key into the slot32 LDS tile.
__device__ __forceinline__ void stage_value_piece(std::uint16_t* values, unsigned key, unsigned chunk, tile::U4 v) {
    const unsigned half = key / 8U, in_half = key % 8U;
#pragma unroll
    for (unsigned e = 0U; e < 4U; ++e) {
        values[8U * ::strix::core::lds_rows::slot32(8U * chunk + 2U * e, half) + in_half] =
            static_cast<std::uint16_t>(v[e] & 0xffffU);
        values[8U * ::strix::core::lds_rows::slot32(8U * chunk + 2U * e + 1U, half) + in_half] =
            static_cast<std::uint16_t>(v[e] >> 16U);
    }
}

} // namespace strix::attn_core::dense
