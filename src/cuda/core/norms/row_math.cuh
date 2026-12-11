#pragma once

#include "../common.cuh"

namespace strix::cuda::core::row_math {

__device__ __forceinline__ float l2_inverse(float square_sum, float epsilon) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(square_sum, epsilon)));
}

__device__ __forceinline__ float rotate_half(float x, float partner, float cosine, float sine, bool add) {
    const float a = __fmul_rn(x, cosine);
    const float b = __fmul_rn(partner, sine);
    return add ? __fadd_rn(a, b) : __fsub_rn(a, b);
}

// Store both elements from the original pair. Split-half and adjacent layouts
// supply the element addresses.
__device__ __forceinline__ void rotate_pair(float& lower, float& upper, float cosine, float sine) {
    const float x = lower, y = upper;
    lower = rotate_half(x, y, cosine, sine, false);
    upper = rotate_half(y, x, cosine, sine, true);
}

// For rows whose rotary contract rounds the cosine product before an FMA.
template <bool Upper>
__device__ __forceinline__ float rotate_half_fma(float x, float partner, float cosine, float sine) {
    return __fmaf_rn(Upper ? partner : -partner, sine, __fmul_rn(x, cosine));
}

}  // namespace strix::cuda::core::row_math

// Keep the exact operand evaluation at each call site. An inline function
// changes operand loading and register allocation in the fused chain.
#define STRIX_CUDA_RMS_INVERSE_RN(square_sum, width, epsilon) \
    __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn((square_sum), (width)), (epsilon))))

namespace strix::cuda::core::row_math {

// The gain-free D128 norm's 256-lane body, including 128 zero lanes.
// Keep the square, warp butterfly, ordered warp fold and BF16 boundary.
__device__ __forceinline__ float rms_bf16_head128(float x, float epsilon, float* warp_squares) {
    const float part = __fadd_rn(0.0F, __fmul_rn(x, x));
    const float sum = ::strix::cuda_core::block_sum256<false>(part, warp_squares);
    const float inverse = STRIX_CUDA_RMS_INVERSE_RN(sum, 128.0F, epsilon);
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(x, inverse)));
}

}  // namespace strix::cuda::core::row_math
