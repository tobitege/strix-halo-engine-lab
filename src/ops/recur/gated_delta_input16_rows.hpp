#pragma once
// F9 `recur`, kind gated_delta, prefill input rows (HIP backend body). BF16 copy of the projection rows that a tiled
// FP16 prefix left to the ladder's per-row launches (prompt_tail::wmma_prefix_rows): those launches stored round_bf16
// values as FP32 (gdn_prefill::store_activation), so float_to_bf16 gives the BF16 bits the FP32-row kernels would read.
// Row layout: q | k | v (conv_width), then z (value_width); conv_width + value_width BF16 outputs per row.
#include <cstdint>

#include <hip/hip_runtime.h>

#include "strix/numeric/bf16_bits.hpp"

namespace strix::ops::recur::prefill {

// Rows first + blockIdx.y; Threads outputs per block along x.
template <std::uint32_t Threads = 256U>
__global__ __launch_bounds__(Threads) void input16_tail_kernel(const float* qkv, const float* z, std::uint64_t stride,
    std::uint32_t conv_width, std::uint32_t value_width, std::uint16_t* x16, std::uint32_t first) {
    const std::uint64_t r = std::uint64_t{first} + blockIdx.y;
    const std::uint32_t outputs = conv_width + value_width;
    const std::uint32_t c = blockIdx.x * Threads + threadIdx.x;
    if (c >= outputs) return;
    const float value = c < conv_width ? qkv[r * stride + c] : z[r * stride + (c - conv_width)];
    x16[r * outputs + c] = numeric::bf16_bits::float_to_bf16(value);
}

}  // namespace strix::ops::recur::prefill
