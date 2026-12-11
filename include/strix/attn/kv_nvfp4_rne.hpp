#pragma once
// Opt-in E4M3 RNE group-scale codec of the NVFP4 KV shadow (--kv nvfp4-rne, kv-nvfp4-g16-row-e4m3-rne-v1). Split out of
// kv_nvfp4_decode.hpp so cache_shadow.hpp can use it without an include cycle (kv_nvfp4_decode.hpp includes cache_shadow.hpp
// for the Int4G16 trait). The default --kv nvfp4 (pow2 scales, kv-nvfp4-g16-row-pow2-v1) does not use anything here.
#include "strix/session/kv_row_codec.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstdint>

#if !defined(STRIX_KVN_HD)
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_KVN_HD __host__ __device__ inline
#else
#define STRIX_KVN_HD inline
#endif
#endif

namespace strix::attn::kv_nvfp4 {
namespace sf = ::strix::weight::scalar_float;

inline constexpr char rne_name[] = "kv-nvfp4-g16-row-e4m3-rne-v1";

// Full E4M3 RNE group scales, with a power-of-two FP32 outer for a head
// row. HIP folds this scale into its BF16 half-multiplier word; CUDA
// keeps the E4M3 byte and FP32 outer in their plane arrays.
STRIX_KVN_HD int rne_outer_exponent(unsigned maximum) {
    if (maximum == 0U) return 0;
    namespace rc = ::strix::kv::row_codec;
    // 6 * 448 = (168 / 128) * 2^11. The floor makes even half of the
    // smallest E4M3 subnormal exactly representable in BF16.
    const int exponent = rc::covering_exponent(maximum, 168U, 11);
    return exponent < -123 ? -123 : exponent;
}

STRIX_KVN_HD float normalized_magnitude(unsigned bits, int exponent) {
    const auto x = ::strix::kv::row_codec::binary(bits);
    const int e = x.exponent - exponent;
    return x.significand != 0U && e >= -16
        ? static_cast<float>(x.significand) * sf::pow2f(e - 7) : 0.0F;
}

STRIX_KVN_HD std::uint8_t rne_scale_code(unsigned maximum, int outer_exponent) {
    if (maximum == 0U) return 0U;
    const auto code = sf::e4m3_encode(normalized_magnitude(maximum, outer_exponent) * 0x1.555556p-3F);
    // A positive group needs a nonzero scale. At the largest outer,
    // code 0x7b or higher could overflow when multiplied by E2M1 6.
    if (outer_exponent == 117 && code > 0x7aU) return 0x7aU;
    return code == 0U ? std::uint8_t{1} : code;
}

STRIX_KVN_HD std::uint8_t rne_code(std::uint16_t bits, int outer_exponent, float inner) {
    if (inner == 0.0F) return 0U;
    const float x = normalized_magnitude(bits & 0x7fffU, outer_exponent);
    return sf::e2m1_encode_scaled((bits & 0x8000U) != 0U ? -x : x, inner);
}

STRIX_KVN_HD std::uint16_t rne_hip_scale(std::uint8_t scale, int exponent) {
    if (scale == 0U) return 0U;
    // Shift the BF16 exponent in integer space, including exact subnormals.
    const unsigned bits = sf::f2u(sf::e4m3(scale)) >> 16U;
    const unsigned mantissa = bits & 127U;
    const int biased = static_cast<int>(bits >> 7U) + exponent - 1;
    return static_cast<std::uint16_t>(biased > 0 ? (static_cast<unsigned>(biased) << 7U) | mantissa
                                                 : (128U | mantissa) >> (1 - biased));
}

}  // namespace strix::attn::kv_nvfp4
