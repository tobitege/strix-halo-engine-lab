#pragma once

#include "core/lowprec_hip/iu4r_rotate.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/weight/host_lowbit.hpp"
#include <hip/hip_fp16.h>

namespace strix::core::iu4r {

// Each wave prepares one H256 activation block for all projections in the CTA.
template <class Load>
__device__ __forceinline__ void stage_row_block(Load load, unsigned lane, unsigned block,
    iu4r_a8::ActivationWords* codes, float* scales) {
    float x[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) x[j] = load(block * 256U + lane * 8U + j);
    rotate256_lane8(x, lane);
    float scale;
    codes[block * 32U + lane] = quantize_lane8(x, scale);
    if (lane == 0U) scales[block] = scale;
}

// One wave reads an output row. The three XOR stages sum each K64 in
// integers. Lane zero folds the four scaled K64 groups in ascending order.
__device__ __forceinline__ float dot_row_block(const std::uint8_t* row, unsigned lane,
    iu4r_a8::ActivationWords activation, float activation_scale, float prior) {
    using Storage = weight::Q4G64Storage;
    const auto* superblock = row + (lane / 16U) * Storage::bytes;
    std::uint32_t packed;
    __builtin_memcpy(&packed, superblock + (lane % 16U) * sizeof(packed), sizeof(packed));
    const auto even = __builtin_bit_cast(int, iu4r_a8::expand_even(packed));
    const auto odd = __builtin_bit_cast(int, iu4r_a8::expand_even(packed >> 4U));
    int dot = STRIX_HIP_SUDOT4(true, even, true, __builtin_bit_cast(int, activation.even), 0, false);
    dot = STRIX_HIP_SUDOT4(true, odd, true, __builtin_bit_cast(int, activation.odd), dot, false);
    dot += __shfl_xor(dot, 4, 32);
    dot += __shfl_xor(dot, 2, 32);
    dot += __shfl_xor(dot, 1, 32);
    const float scale = __half2float(__ushort_as_half(Storage::scale_bits(superblock, (lane / 8U) % 2U))) * activation_scale;
#pragma unroll
    for (int first = 0; first < 32; first += 8)
        prior = fmaf(__shfl(scale, first, 32), static_cast<float>(__shfl(dot, first, 32)), prior);
    return prior;
}

__device__ __forceinline__ float dot_row(const std::uint8_t* row, const void* activation, unsigned width, unsigned lane) {
    const auto* codes = static_cast<const iu4r_a8::ActivationWords*>(activation);
    const auto* scales = reinterpret_cast<const float*>(codes + width / 8U);
    float sum = 0.0F;
    for (unsigned block = 0; block < width / 256U; ++block) {
        sum = dot_row_block(row + block * 2U * weight::Q4G64Storage::bytes, lane,
            codes[block * 32U + lane], scales[block], sum);
    }
    return sum;
}

}  // namespace strix::core::iu4r
