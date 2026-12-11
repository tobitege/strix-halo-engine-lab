#pragma once

#include "attn_core/masks.hpp"
#include "common.cuh"
#include "strix/cuda_core/attention.hpp"

namespace strix::cuda_core::split_kv {

struct Rows {
    const std::uint32_t* pos0;
    const std::uint32_t* pos;
};

__device__ __forceinline__ std::uint32_t row_pos(const Rows& rows, std::uint32_t row) {
    return rows.pos ? rows.pos[row] : *rows.pos0 + row;
}

// Split providers keep their existing partial layout and exponent base.
// Each output element merges the live tiles in ascending position order.
template <unsigned Dim, class Partials>
__global__ void __launch_bounds__(Dim)
merge(AttentionDims dims, Rows positions, Partials partials, const float* gate, GroupedView gate_view, float* out) {
    const unsigned row = blockIdx.x / dims.heads, head = blockIdx.x % dims.heads;
    const unsigned feature = threadIdx.x, group = dims.heads / dims.kv_heads;
    const auto records = partials.query(row, head, group, dims.kv_heads);
    const unsigned count = 1U + row_pos(positions, row) / Partials::tile;
    float maximum = attn_core::mask::excluded_score;
    for (unsigned tile = 0; tile < count; ++tile)
        maximum = fmaxf(maximum, records.stats(tile).x);
    float num = 0.0F, den = 0.0F;
    for (unsigned tile = 0; tile < count; ++tile) {
        const auto stats = records.stats(tile);
        const float weight = Partials::exp(stats.x - maximum);
        den = __fmaf_rn(weight, stats.y, den);
        num = __fmaf_rn(weight, records.value(tile, feature), num);
    }
    float result = num / den;
    if (gate != nullptr)
        result *= cc_sigmoid(gate[std::size_t{row} * gate_view.rs() + std::size_t{head} * gate_view.gs() + feature]);
    out[(std::size_t{row} * dims.heads + head) * Dim + feature] = result;
}

}  // namespace strix::cuda_core::split_kv
