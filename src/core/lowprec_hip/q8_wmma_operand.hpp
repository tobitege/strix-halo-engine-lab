#pragma once

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/numeric/bf16_bits.hpp"

namespace strix::core::q8_wmma {

enum class OperandForm { F16Product, Bf16CodeScaleK32 };

using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using Accumulator = float __attribute__((ext_vector_type(8)));
using Bf16Fragment = short __attribute__((ext_vector_type(16)));

template <OperandForm Form>
__device__ __forceinline__ _Float16 operand(float value) {
    if constexpr (Form == OperandForm::Bf16CodeScaleK32)
        return __builtin_bit_cast(_Float16, numeric::bf16_bits::float_to_bf16(value));
    else
        return static_cast<_Float16>(value);
}

template <OperandForm Form>
__device__ __forceinline__ _Float16 weight(float scale, signed char code) {
    if constexpr (Form == OperandForm::Bf16CodeScaleK32) return operand<Form>(static_cast<float>(code));
    else return operand<Form>(scale * static_cast<float>(code));
}

// The second activation plane recovers the bits lost in the first BF16 conversion.
__device__ __forceinline__ _Float16 residual(float value, _Float16 high) {
    return operand<OperandForm::Bf16CodeScaleK32>(value -
        numeric::bf16_bits::bf16_to_float(__builtin_bit_cast(unsigned short, high)));
}

template <OperandForm Form>
__device__ __forceinline__ Accumulator dot(HalfFragment a, HalfFragment b, Accumulator acc) {
    if constexpr (Form == OperandForm::Bf16CodeScaleK32)
        return STRIX_HIP_WMMA_BF16(__builtin_bit_cast(Bf16Fragment, a), __builtin_bit_cast(Bf16Fragment, b), acc);
    else
        return STRIX_HIP_WMMA_F16(a, b, acc);
}

__device__ __forceinline__ Accumulator scale_dot(float scale, Accumulator block, Accumulator total) {
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) total[e] = __builtin_fmaf(scale, block[e], total[e]);
    return total;
}

__device__ __forceinline__ Accumulator scale_k32(float scale, Accumulator block, Accumulator total) {
    return scale_dot(scale, block, total);
}

}  // namespace strix::core::q8_wmma
