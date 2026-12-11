#pragma once

#include <cstddef>
#include <cstdint>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::core {

// The H3 block kernels below are static (one copy per including TU); TUs that only take the snapshot leave them
// unused.

// Snapshot the residual for a consumer with BF16 input, leaving the live stream in FP32.
template <class = void>
__global__ void __launch_bounds__(256) copy_residual_to_bf16_kernel(const float* __restrict__ input,
    std::uint16_t* __restrict__ output, std::uint64_t count) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = numeric::bf16_bits::float_to_bf16(input[i]);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256) add_bf16_gated_residual_kernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ g, std::uint32_t rows, std::uint32_t n) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(rows) * n) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / n), c = static_cast<std::uint32_t>(i % n);
    x[i] = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(x[i]) + numeric::bf16_bits::bf16_to_float(o[i]) * numeric::bf16_bits::bf16_to_float(g[static_cast<std::size_t>(mod_row[r]) * n + c]));
}

[[maybe_unused]] static __global__ void __launch_bounds__(256) add_bf16_residual_kernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o, std::uint64_t n) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(o[i]) + numeric::bf16_bits::bf16_to_float(x[i]));
}

}  // namespace strix::core
