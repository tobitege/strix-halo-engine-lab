#pragma once

#include "ptx.cuh"

#include <cuda_runtime.h>

namespace strix::cuda_core::index_bf16 {

// Each warp covers 16 keys, accumulating all query heads in groups of 8.
// P binds a causal key count, BF16 operand readers and the head weights.
template <class P>
__global__ __launch_bounds__(128) void score(typename P::Args args) {
    constexpr unsigned width = P::width, heads = P::heads;
    static_assert(width % 16U == 0U && heads % 8U == 0U);
    const unsigned row = blockIdx.y;
    const unsigned lane = threadIdx.x % 32U;
    const unsigned g = lane / 4U, pair = lane % 4U;
    const unsigned first = blockIdx.x * 64U + (threadIdx.x / 32U) * 16U;
    const unsigned count = P::count(args, row);
    if (first >= count) return;
    const auto key_pair = [&](unsigned key, unsigned dim) {
        if (key >= count) return 0U;
        return unsigned(P::key(args, key, dim)) | (unsigned(P::key(args, key, dim + 1U)) << 16U);
    };
    unsigned a[width / 16U][4];
#pragma unroll
    for (unsigned k = 0; k < width / 16U; ++k) {
        const unsigned d = 16U * k + 2U * pair;
        a[k][0] = key_pair(first + g, d);
        a[k][1] = key_pair(first + g + 8U, d);
        a[k][2] = key_pair(first + g, d + 8U);
        a[k][3] = key_pair(first + g + 8U, d + 8U);
    }
    float lo = 0.0F, hi = 0.0F;
#pragma unroll
    for (unsigned h = 0; h < heads; h += 8U) {
        const auto query_pair = [&](unsigned dim) {
            return unsigned(P::query(args, row, h + g, dim)) |
                   (unsigned(P::query(args, row, h + g, dim + 1U)) << 16U);
        };
        float dot[4] = {};
#pragma unroll
        for (unsigned k = 0; k < width / 16U; ++k) {
            const unsigned d = 16U * k + 2U * pair;
            ::strix::cuda::core::ptx::mma_bf16(dot, a[k][0], a[k][1], a[k][2], a[k][3], query_pair(d), query_pair(d + 8U));
        }
        const float w0 = P::weight(args, row, h + 2U * pair), w1 = P::weight(args, row, h + 2U * pair + 1U);
        lo = fmaf(fmaxf(dot[0], 0.0F), w0, lo);
        lo = fmaf(fmaxf(dot[1], 0.0F), w1, lo);
        hi = fmaf(fmaxf(dot[2], 0.0F), w0, hi);
        hi = fmaf(fmaxf(dot[3], 0.0F), w1, hi);
    }
    lo += __shfl_xor_sync(0xffffffffU, lo, 1);
    lo += __shfl_xor_sync(0xffffffffU, lo, 2);
    hi += __shfl_xor_sync(0xffffffffU, hi, 1);
    hi += __shfl_xor_sync(0xffffffffU, hi, 2);
    if (pair == 0U) {
        if (first + g < count) P::store(args, row, first + g, lo);
        if (first + g + 8U < count) P::store(args, row, first + g + 8U, hi);
    }
}

}  // namespace strix::cuda_core::index_bf16
