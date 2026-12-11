#pragma once

#if defined(__HIPCC__)
#define STRIX_PLE_VALUE_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_PLE_VALUE_INLINE inline
#endif

namespace strix::core::ple_value_norm {

// The separate schedule stores this product as FP32 before using it in a sum.
STRIX_PLE_VALUE_INLINE float gated_product(float value, float gate) {
#if defined(__HIP_DEVICE_COMPILE__)
    float product;
    asm("v_mul_f32 %0, %1, %2" : "=v"(product) : "v"(value), "v"(gate));
    return product;
#else
    volatile float product = value * gate;
    return product;
#endif
}

STRIX_PLE_VALUE_INLINE float square_add(float sum, float value) {
    return sum + value * value;
}

STRIX_PLE_VALUE_INLINE float scale(float value, float inverse_rms, float weight) {
    return value * inverse_rms * weight;
}

}  // namespace strix::core::ple_value_norm

#undef STRIX_PLE_VALUE_INLINE
