#pragma once

#include "strix/attn/cache_rows.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DFLASH_MATH_HD __host__ __device__
#else
#define STRIX_DFLASH_MATH_HD
#endif

namespace strix::spec::dflash::row_ops {

using weight::scalar_float::bf16_round;

STRIX_DFLASH_MATH_HD inline float decode_bf16(std::uint16_t value) {
    return attn::cache_rows::decode(value);
}

STRIX_DFLASH_MATH_HD inline float conv_coefficient(float value) { return value; }
STRIX_DFLASH_MATH_HD inline float conv_coefficient(std::uint16_t value) { return decode_bf16(value); }

// Fixed FP32 reduction. Tail products go into lane zero before the tree.
template <class Product>
STRIX_DFLASH_MATH_HD float ordered_dot(unsigned size, Product product) {
    float partials[8]{};
    unsigned i = 0U;
    const unsigned full = size - size % 8U;
    for (; i < full; i += 8U)
        for (unsigned lane = 0U; lane < 8U; ++lane) partials[lane] += product(i + lane);
    for (; i < size; ++i) partials[0] += product(i);
    return ((partials[0] + partials[1]) + (partials[2] + partials[3])) +
           ((partials[4] + partials[5]) + (partials[6] + partials[7]));
}

// One element of the per-block causal convolution. The unrounded arithmetic
// is shared with the host reference. BF16 resident rows narrow at the output.
template <class Weight, bool RoundBf16 = false>
struct GroupedDeltaConvolution {
    const float* input;     // [block][width]
    const Weight* base;     // [2][taps][width]
    const float* delta;     // [block][2][taps][groups]
    float* output;
    unsigned width, taps, group, side;

    STRIX_DFLASH_MATH_HD float value(unsigned row, unsigned channel) const {
        const auto groups = width / group;
        const auto stride = std::size_t{2U} * taps * groups;
        float acc = 0.0F;
        for (unsigned tap = 0U; tap < taps && tap <= row; ++tap) {
            const auto coefficient = std::size_t{side} * taps + tap;
            const float coeff = conv_coefficient(base[coefficient * width + channel]) +
                                delta[std::size_t{row} * stride + coefficient * groups + channel / group];
            acc += coeff * input[std::size_t{row - tap} * width + channel];
        }
        if constexpr (RoundBf16) acc = bf16_round(acc);
        return acc;
    }

    STRIX_DFLASH_MATH_HD void operator()(std::size_t i) const {
        output[i] = value(static_cast<unsigned>(i / width), static_cast<unsigned>(i % width));
    }
};

}  // namespace strix::spec::dflash::row_ops

#undef STRIX_DFLASH_MATH_HD
