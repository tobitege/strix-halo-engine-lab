#pragma once

#include "index_score_tile.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::attn_core::idx {

// One wave owns a key in each of four rounds. The CTA stages each live row's query once,
// then shares it across eight waves. A key stays in registers for every live row.
template <unsigned Rows, unsigned Heads, class Key, bool Maxima, class ReduceHeads, class Views>
__global__ __launch_bounds__(kDecodeWaves * 32U) void decode_score_tile_kernel(
    Views views, const Key* keys, unsigned scored_blocks, unsigned head_dim, float* maxima) {
#pragma clang fp contract(off)
    static_assert(Rows >= 1U && Rows <= kDecodeRows);
    static_assert(!Maxima || Rows == 1U);
    constexpr unsigned query_width = Heads * kDecodeDim;
    static_assert(Heads != 0U && Heads <= 32U && (Heads & (Heads - 1U)) == 0U);
    static_assert(Rows * query_width * sizeof(float) <= 16U * 1024U);
    if constexpr (requires { views.halt; })
        if (views.halt && *views.halt) return; // draft-step stage gate of views that carry one (nullptr = ungated)
    const unsigned first = blockIdx.x * kDecodeKeys;
    if (first >= scored_blocks) return;
    const unsigned remaining = scored_blocks - first;
    const unsigned capped = first + (remaining < kDecodeKeys ? remaining : kDecodeKeys);
    const unsigned end = decode_live_end(views.blocks, first, capped);
    if (end == first) return; // Uniform, before any query/key read or barrier.

    __shared__ __align__(16) float query[Rows][query_width];
    __shared__ float block_scores[Maxima ? kDecodeKeys : 1U];
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
        if (views.blocks[row] <= first) continue;
#pragma unroll
        for (unsigned d = threadIdx.x; d < query_width; d += kDecodeWaves * 32U)
            query[row][d] = views.index_query[row][d];
    }
    __syncthreads();

    const unsigned wave = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const float scale = sqrtf(static_cast<float>(head_dim));
#pragma unroll 1
    for (unsigned step = 0; step < kDecodeKeys / kDecodeWaves; ++step) {
        const unsigned b = decode_wave_key(first, wave, step);
        float score = -INFINITY;
        if (b < end) {
            float k[4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const auto x = keys[std::size_t{b} * kDecodeDim + lane + 32U * j];
                if constexpr (std::is_same_v<Key, std::uint16_t>) k[j] = __uint_as_float(static_cast<unsigned>(x) << 16U);
                else k[j] = x;
            }
#pragma unroll
            for (unsigned row = 0; row < Rows; ++row) {
                if (b >= views.blocks[row]) continue;
                float partial[Heads];
#pragma unroll
                for (unsigned h = 0; h < Heads; ++h) {
                    const auto* q = query[row] + h * kDecodeDim + lane;
                    partial[h] = decode_leaf(q[0], q[32], q[64], q[96], k[0], k[1], k[2], k[3]);
                }
                ReduceHeads{}(partial, lane);
                float total = 0.0F;
#pragma unroll
                for (unsigned h = 0; h < Heads; ++h)
                    total += fmaxf(__shfl(partial[0], static_cast<int>((32U / Heads) * h), 32), 0.0F);
                score = total / scale;
                if (lane == 0U) views.block_scores[row][b] = score;
            }
        }
        if constexpr (Maxima) if (lane == 0U) block_scores[b - first] = score;
    }

    if constexpr (Maxima) {
        __syncthreads();
        const unsigned group = threadIdx.x * 4U;
        if (group < end - first) {
            const float* s = block_scores + group;
            maxima[(first + group) / 4U] = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        }
    }
}

} // namespace strix::attn_core::idx
