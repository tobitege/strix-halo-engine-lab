#pragma once
// Software IEEE binary16 bits (round to nearest even, subnormals, overflow to infinity), identical on every host compiler
// (GCC, Clang, MSVC) and in HIP / CUDA device code. A NaN input maps to a quiet NaN of the same sign (payload not kept);
// every non-NaN value matches a hardware float -> half conversion bit for bit. Callers that have _Float16 may keep it
// (strix/attn/cache_shadow.hpp does on HIP and on GCC/Clang hosts); tests/cache_shadow_tests.cpp checks the two agree.
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_F16_BITS_HD __host__ __device__
#else
#define STRIX_F16_BITS_HD
#endif

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (!defined(_MSC_VER) || defined(__clang__)))
#define STRIX_F16_BITS_COPY __builtin_memcpy
#else
// The host pass of NVCC can use MSVC, and its device pass then keeps the MSVC front end (no GNU builtins);
// CUDA declares memcpy for device code, which lowers the same 4-byte copy.
#define STRIX_F16_BITS_COPY std::memcpy
#endif

namespace strix::numeric::f16_bits {

STRIX_F16_BITS_HD inline std::uint16_t f32_to_f16_bits(float f) {
    std::uint32_t x;
    STRIX_F16_BITS_COPY(&x, &f, 4);
    const std::uint32_t sign = (x >> 16U) & 0x8000U, e = (x >> 23U) & 0xffU, m = x & 0x7fffffU;
    if (e == 0xffU) return static_cast<std::uint16_t>(sign | 0x7c00U | (m ? 0x200U : 0U));
    const int exp = static_cast<int>(e) - 112;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00U);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t full = m | 0x800000U, shift = static_cast<std::uint32_t>(14 - exp);
        std::uint32_t half = full >> shift;
        const std::uint32_t rem = full & ((1U << shift) - 1U), mid = 1U << (shift - 1U);
        if (rem > mid || (rem == mid && (half & 1U))) ++half;
        return static_cast<std::uint16_t>(sign | half);
    }
    std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10U) | (m >> 13U);
    const std::uint32_t rem = m & 0x1fffU;
    if (rem > 0x1000U || (rem == 0x1000U && (half & 1U))) ++half;
    return static_cast<std::uint16_t>(sign | half);
}

STRIX_F16_BITS_HD inline float f16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U, e = (h >> 10U) & 0x1fU, m = h & 0x3ffU;
    std::uint32_t x;
    if (e == 0U) {
        if (m == 0U) x = sign;
        else {  // subnormal: m * 2^-24, exact in F32
            float v = static_cast<float>(m) * 0x1p-24f;
            STRIX_F16_BITS_COPY(&x, &v, 4);
            x |= sign;
        }
    } else if (e == 31U) x = sign | 0x7f800000U | (m << 13U);
    else x = sign | ((e + 112U) << 23U) | (m << 13U);
    float f;
    STRIX_F16_BITS_COPY(&f, &x, 4);
    return f;
}

}  // namespace strix::numeric::f16_bits
#undef STRIX_F16_BITS_HD
#undef STRIX_F16_BITS_COPY
