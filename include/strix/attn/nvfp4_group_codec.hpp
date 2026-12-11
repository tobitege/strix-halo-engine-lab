#pragma once

#include "strix/weight/formats/scalar_float.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_NVFP4_KV_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_NVFP4_KV_INLINE inline
#endif

namespace strix::attn::nvfp4_group {

namespace sf = weight::scalar_float;
inline constexpr unsigned width = 16U;

struct Pair {
    float low, high;
};

#if defined(__CUDA_ARCH__) && __CUDACC_VER_MAJOR__ >= 13 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRIX_NVFP4_KV_NATIVE 1

__device__ __forceinline__ Pair from_half_pair(std::uint32_t pair) {
    Pair out{};
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(out.low), "=f"(out.high) : "r"(pair));
    return out;
}
#endif

STRIX_NVFP4_KV_INLINE std::uint16_t pack_scales(Pair s) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(s.low), "f"(s.high));
    return bits;
#else
    return static_cast<std::uint16_t>(sf::e4m3_encode(s.low) | (unsigned{sf::e4m3_encode(s.high)} << 8U));
#endif
}

STRIX_NVFP4_KV_INLINE Pair unpack_scales(std::uint16_t bits) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bits));
    return from_half_pair(halves);
#else
    return {sf::e4m3(static_cast<std::uint8_t>(bits)), sf::e4m3(static_cast<std::uint8_t>(bits >> 8U))};
#endif
}

STRIX_NVFP4_KV_INLINE std::uint8_t pack_pair(Pair normalized) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint16_t bits;
    asm("{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, %2, %1; mov.b16 %0, {packed, 0}; }"
        : "=h"(bits) : "f"(normalized.low), "f"(normalized.high));
    return static_cast<std::uint8_t>(bits);
#else
    return static_cast<std::uint8_t>(sf::e2m1_encode(normalized.low) |
                                    (unsigned{sf::e2m1_encode(normalized.high)} << 4U));
#endif
}

STRIX_NVFP4_KV_INLINE Pair unpack_pair(std::uint8_t bits) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t halves;
    asm("{ .reg .b8 packed, padding; mov.b16 {packed, padding}, %1; cvt.rn.f16x2.e2m1x2 %0, packed; }"
        : "=r"(halves) : "h"(static_cast<std::uint16_t>(bits)));
    return from_half_pair(halves);
#else
    return {sf::e2m1(static_cast<std::uint8_t>(bits & 15U)), sf::e2m1(static_cast<std::uint8_t>(bits >> 4U))};
#endif
}

STRIX_NVFP4_KV_INLINE std::uint32_t decode_bf16_pair(std::uint8_t bits, float scale) {
    const auto codes = unpack_pair(bits);
    const float low = codes.low * scale;
    const float high = codes.high * scale;
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t pairs;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pairs) : "f"(low), "f"(high));
    return pairs;
#else
    return std::uint32_t{sf::bf16_encode(low)} | (std::uint32_t{sf::bf16_encode(high)} << 16U);
#endif
}

STRIX_NVFP4_KV_INLINE Pair scale_candidates(float maximum) {
    return {maximum / 6.0F, maximum * 0.25F};
}

STRIX_NVFP4_KV_INLINE std::uint8_t quantize(Pair x, float scale) {
    if (scale == 0.0F) {
        // Preserve the sign of underflowed values without dividing by zero.
        return static_cast<std::uint8_t>(((sf::f2u(x.low) >> 28U) & 8U) |
                                        ((sf::f2u(x.high) >> 24U) & 128U));
    }
    return pack_pair({x.low / scale, x.high / scale});
}

STRIX_NVFP4_KV_INLINE float abs(float x) { return sf::u2f(sf::f2u(x) & 0x7fffffffU); }

STRIX_NVFP4_KV_INLINE float error(Pair x, std::uint8_t packed, float scale) {
    const auto codes = unpack_pair(packed);
    // Scale each contribution before summing so a finite BF16 row cannot
    // overflow the reducer even for inputs far above the E4M3 range.
    return abs(codes.low * scale - x.low) / float{width} +
           abs(codes.high * scale - x.high) / float{width};
}

// Reciprocal-scale group encoder (identity kv-nvfp4-g16-paged16-mae-v2, the default paged16 writer on CUDA). One group of
// 16 FP32 values -> 8 E2M1x2 bytes (low nibble = even element) + one E4M3 scale, unit outer scale. The two candidate
// scales are s6 = e4m3(min(amax * (1/6), 448)) and s4 = e4m3(min(amax * 0.25, 448)) (the four-over-six choice); the codes
// are e2m1_rn_satfinite(x * (1 / s)) (0 when s == 0), one reciprocal per candidate instead of 16 divides. s4 is kept only
// when its sum of absolute reconstruction errors is strictly smaller; the sums fold pairwise (i, i + 8), (i, i + 4), ... .
inline constexpr const char* kRecipIdentity = "kv-nvfp4-g16-paged16-mae-v2";

STRIX_NVFP4_KV_INLINE float recip_error(const float* x, const std::uint8_t* codes, float scale) {
    float e[width];
    for (unsigned i = 0; i < width / 2U; ++i) {
        const auto r = unpack_pair(codes[i]);
        e[2U * i] = abs(r.low * scale - x[2U * i]);
        e[2U * i + 1U] = abs(r.high * scale - x[2U * i + 1U]);
    }
    for (unsigned half = width / 2U; half > 0U; half /= 2U)
        for (unsigned i = 0; i < half; ++i) e[i] += e[i + half];
    return e[0];
}

STRIX_NVFP4_KV_INLINE std::uint8_t encode_4o6(const float* x, std::uint8_t* codes) {
    float amax = 0.0F;
    for (unsigned i = 0; i < width; ++i) amax = abs(x[i]) > amax ? abs(x[i]) : amax;
    const float c6 = amax * (1.0F / 6.0F), c4 = amax * 0.25F;
    const auto bits = pack_scales({c6 < 448.0F ? c6 : 448.0F, c4 < 448.0F ? c4 : 448.0F});
    const auto s = unpack_scales(bits);
    const float inv6 = s.low > 0.0F ? 1.0F / s.low : 0.0F, inv4 = s.high > 0.0F ? 1.0F / s.high : 0.0F;
    std::uint8_t p6[width / 2U], p4[width / 2U];
    for (unsigned i = 0; i < width / 2U; ++i) {
        p6[i] = pack_pair({x[2U * i] * inv6, x[2U * i + 1U] * inv6});
        p4[i] = pack_pair({x[2U * i] * inv4, x[2U * i + 1U] * inv4});
    }
    const bool four = recip_error(x, p4, s.high) < recip_error(x, p6, s.low);
    for (unsigned i = 0; i < width / 2U; ++i) codes[i] = four ? p4[i] : p6[i];
    return static_cast<std::uint8_t>(four ? bits >> 8U : bits & 0xFFU);
}

// Writer rule of the paged16 NVFP4 layout (one reader for both). mae_v1 = kv-nvfp4-g16-paged16-mae-v1 (x / s, amax / 6,
// scaled pair errors; selectable with --kv nvfp4-mae-v1); reciprocal_scale = kv-nvfp4-g16-paged16-mae-v2 (encode_4o6
// bytes: reciprocal multiply, pairwise error tree; the CUDA default).
enum class Rule : std::uint8_t { mae_v1 = 0, reciprocal_scale = 1 };

// Lane form of encode_4o6 for writers where eight lanes own the eight pairs of a group (pair i = elements 2i, 2i + 1).
// recip_begin quantises the lane's pair with both candidates; the caller folds the four error terms over lanes with
// xor 4, 2, 1 (the pairwise tree (i, i + 8), (i, i + 4), (i, i + 2) on the even and odd elements), then recip_pick adds
// even + odd like the final (0, 1) step. Products and the reciprocal are rounded on their own (no contraction).
STRIX_NVFP4_KV_INLINE float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
STRIX_NVFP4_KV_INLINE float reciprocal_rn(float s) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return s > 0.0F ? __fdiv_rn(1.0F, s) : 0.0F;
#else
    return s > 0.0F ? 1.0F / s : 0.0F;
#endif
}

struct RecipLane {
    std::uint16_t scale_bits;  // E4M3 (s6 | s4 << 8)
    std::uint8_t six, four;    // the lane's E2M1x2 byte under each candidate
    Pair e6, e4;               // |r * s - x| of the even / odd element; folded over lanes by the caller
};

STRIX_NVFP4_KV_INLINE RecipLane recip_begin(Pair x, float amax) {
    const float c6 = mul_rn(amax, 1.0F / 6.0F), c4 = mul_rn(amax, 0.25F);
    const auto bits = pack_scales({c6 < 448.0F ? c6 : 448.0F, c4 < 448.0F ? c4 : 448.0F});
    const auto s = unpack_scales(bits);
    const float inv6 = reciprocal_rn(s.low), inv4 = reciprocal_rn(s.high);
    const auto six = pack_pair({mul_rn(x.low, inv6), mul_rn(x.high, inv6)});
    const auto four = pack_pair({mul_rn(x.low, inv4), mul_rn(x.high, inv4)});
    const auto r6 = unpack_pair(six), r4 = unpack_pair(four);
    return {bits, six, four,
            {abs(mul_rn(r6.low, s.low) - x.low), abs(mul_rn(r6.high, s.low) - x.high)},
            {abs(mul_rn(r4.low, s.high) - x.low), abs(mul_rn(r4.high, s.high) - x.high)}};
}

struct RecipCode {
    std::uint8_t code, scale;
};

STRIX_NVFP4_KV_INLINE RecipCode recip_pick(const RecipLane& lane) {
    const bool four = lane.e4.low + lane.e4.high < lane.e6.low + lane.e6.high;
    return {four ? lane.four : lane.six,
            static_cast<std::uint8_t>(four ? lane.scale_bits >> 8U : lane.scale_bits & 0xFFU)};
}

STRIX_NVFP4_KV_INLINE void decode_4o6(const std::uint8_t* codes, std::uint8_t scale, float* out) {
    const float s = unpack_scales(static_cast<std::uint16_t>(scale)).low;
    for (unsigned i = 0; i < width / 2U; ++i) {
        const auto r = unpack_pair(codes[i]);
        out[2U * i] = r.low * s;
        out[2U * i + 1U] = r.high * s;
    }
}

}  // namespace strix::attn::nvfp4_group

#undef STRIX_NVFP4_KV_NATIVE
#undef STRIX_NVFP4_KV_INLINE
