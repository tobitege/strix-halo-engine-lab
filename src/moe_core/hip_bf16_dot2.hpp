#pragma once

#include <cstdint>

namespace strix::moe_core {
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::uint32_t pack_bf16_pair(std::uint16_t lo, std::uint16_t hi) {
    return std::uint32_t{lo} | (std::uint32_t{hi} << 16U);
}

#if defined(__HIPCC__)
// = __forceinline__, spelled without the HIP runtime header so host-compiled includers parse it.
__device__ inline __attribute__((always_inline)) float hip_bf16_dot2(std::uint32_t a, std::uint32_t b, float sum) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
    float out;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(sum));
    return out;
#else
    (void)a;
    (void)b;
    (void)sum;
    __builtin_trap();
#endif
}
#endif
} // namespace strix::moe_core
