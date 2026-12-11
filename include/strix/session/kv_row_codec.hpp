#pragma once

#include "strix/kv_storage.hpp"
#include "strix/attn/kv_int8_token.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <span>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_CODEC_HD __host__ __device__ inline
#else
#define STRIX_KV_CODEC_HD inline
#endif

namespace strix::kv::row_codec {

namespace sf = weight::scalar_float;
inline constexpr unsigned fp8_group = operand(Form::e4m3_e8m0_g32).scales.group_size;
inline constexpr unsigned fp4_group = operand(Form::nvfp4_g16_row).scales.group_size;

STRIX_KV_CODEC_HD unsigned magnitude(std::uint16_t bits) { return bits & 0x7fffU; }
STRIX_KV_CODEC_HD bool finite(unsigned magnitude_bits) { return magnitude_bits < 0x7f80U; }

struct Binary {
    int exponent;
    unsigned significand; // Seven fraction bits and an explicit leading one.
};

// Incoming BF16 bits are normalized with integer operations, including BF16
// subnormals. Scaling thresholds are compared before any floating division.
STRIX_KV_CODEC_HD Binary binary(unsigned bits) {
    const auto raw_exp = bits >> 7U;
    if (raw_exp != 0U) return {static_cast<int>(raw_exp) - 127, 128U + (bits & 127U)};
    int e = -126;
    for (; bits < 128U && bits != 0U; bits <<= 1U) --e;
    return {e, bits};
}

STRIX_KV_CODEC_HD int covering_exponent(unsigned maximum, unsigned significand, int exponent) {
    const auto x = binary(maximum);
    return x.exponent - exponent + (x.significand > significand ? 1 : 0);
}

// E8M0 [2^-127, 2^127], with exponent code 255 reserved. For NVFP4 the
// outer multiplier is a normal FP32 power of two and the E4M3 block
// multiplier is a power in [2^-6, 2^8]. Zero rows/groups use scale one.
template <Form F>
STRIX_KV_CODEC_HD int outer_exponent(unsigned row_maximum) {
    if constexpr (F == Form::nvfp4_g16_row) {
        if (row_maximum == 0U) return 0;
        const auto e = covering_exponent(row_maximum, 192U, 2) - 8;
        return e < -126 ? -126 : e;
    } else {
        return 0;
    }
}

template <Form F>
STRIX_KV_CODEC_HD int group_exponent(unsigned maximum, int outer) {
    if (maximum == 0U) return 0;
    if constexpr (F == Form::e4m3_e8m0_g32) {
        const auto e = covering_exponent(maximum, 224U, 8);
        return e < -127 ? -127 : e;
    } else {
        const auto e = covering_exponent(maximum, 192U, 2) - outer;
        return e < -6 ? -6 : e;
    }
}

template <Form F>
STRIX_KV_CODEC_HD std::uint8_t scale_code(int e) {
    if constexpr (F == Form::e4m3_e8m0_g32) return static_cast<std::uint8_t>(e + 127);
    else return static_cast<std::uint8_t>((e + 7) << 3); // Normal E4M3 power of two.
}

template <Form F>
STRIX_KV_CODEC_HD std::uint8_t code(std::uint16_t bits, int exponent, bool zero_group) {
    if (zero_group) return 0U;
    const auto x = binary(magnitude(bits));
    const auto e = x.exponent - exponent;
    // Ratios below 2^-12 round to zero in both formats. Bypassing them
    // also keeps the floating conversion independent of subnormal handling.
    float ratio = x.significand != 0U && e >= -12
                      ? static_cast<float>(x.significand) * sf::pow2f(e - 7) : 0.0F;
    if ((bits & 0x8000U) != 0U) ratio = -ratio;
    if constexpr (F == Form::e4m3_e8m0_g32) return sf::e4m3_encode(ratio);
    else return sf::e2m1_encode(ratio);
}

template <Form F>
STRIX_KV_CODEC_HD bool finite_value(std::uint8_t packed, int exponent) {
    // Double represents the exact decoded significand and scaled value
    // across the full BF16 domain, including both FP32 overflow boundaries.
    const float u = F == Form::e4m3_e8m0_g32 ? sf::e4m3(packed) : sf::e2m1(packed);
    return ::fabs(::ldexp(static_cast<double>(u), exponent)) <= 0x1.fffffep127;
}

namespace detail {

template <Form F, bool Write>
inline bool pack_head(std::span<const std::uint16_t> source, std::uint8_t* codes, std::uint8_t* scales, float* outer) {
    constexpr unsigned group = F == Form::e4m3_e8m0_g32 ? fp8_group : fp4_group;
    unsigned maximum = 0U;
    for (const auto bits : source) maximum = std::max(maximum, magnitude(bits));
    if (!finite(maximum)) return false;
    if constexpr (F == Form::int8_token) {
        namespace i8 = attn::kv_int8_token;
        if constexpr (Write) {
            const float scale = i8::scale(sf::u2f(maximum << 16U));
            *reinterpret_cast<float*>(scales) = scale;
            for (std::size_t i = 0; i < source.size(); ++i)
                reinterpret_cast<std::int8_t*>(codes)[i] =
                    static_cast<std::int8_t>(i8::code(sf::u2f(std::uint32_t{source[i]} << 16U), scale));
        }
        return true;
    }
    const int outer_e = outer_exponent<F>(maximum);
    if constexpr (Write && F == Form::nvfp4_g16_row) *outer = sf::pow2f(outer_e);
    for (std::size_t first = 0; first < source.size(); first += group) {
        const auto values = source.subspan(first, std::min<std::size_t>(group, source.size() - first));
        unsigned group_maximum = 0U;
        for (const auto bits : values) group_maximum = std::max(group_maximum, magnitude(bits));
        const int e = group_exponent<F>(group_maximum, outer_e);
        if constexpr (Write) scales[first / group] = scale_code<F>(e);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto packed = code<F>(values[i], e + outer_e, group_maximum == 0U);
            if constexpr (!Write) {
                if (!finite_value<F>(packed, e + outer_e)) return false;
            } else if constexpr (F == Form::e4m3_e8m0_g32) {
                codes[first + i] = packed;
            } else {
                auto& byte = codes[(first + i) / 2U];
                byte = i % 2U == 0U ? packed : static_cast<std::uint8_t>(byte | (packed << 4U));
            }
        }
    }
    return true;
}

template <Form F>
inline bool pack_rows(const PlaneLayout& layout, void* base, std::span<const std::uint16_t> source,
                      std::span<const std::uint32_t> destinations) {
    const auto width = std::size_t{layout.shape.kv_heads} * layout.shape.head_dim;
    const auto view = layout.view(base);
    auto* codes = static_cast<std::uint8_t*>(base);
    auto* scales = codes + layout.scale_offset;
    auto* outer = codes + layout.outer_offset;
    for (const bool write : {false, true}) {
        for (std::size_t i = 0; i < destinations.size(); ++i) {
            const auto row = destinations[i];
            for (std::size_t h = 0; h < layout.shape.kv_heads; ++h) {
                const auto input = source.subspan(i * width + h * layout.shape.head_dim, layout.shape.head_dim);
                if (!write) {
                    if (!pack_head<F, false>(input, nullptr, nullptr, nullptr)) return false;
                } else {
                    pack_head<F, true>(input,
                        codes + h * view.plane_stride_bytes + row * view.row_stride_bytes,
                        scales + h * view.scale_plane_stride_bytes + row * view.scale_row_stride_bytes,
                        reinterpret_cast<float*>(outer + h * view.outer_plane_stride_bytes +
                                                 row * view.outer_row_stride_bytes));
                }
            }
        }
    }
    return true;
}

} // namespace detail

// Sources are contiguous [row][head][feature]. Destinations are disjoint
// physical rows in an independently owned operand slab. Reject the entire
// batch before writing on bad geometry, nonfinite input or widened overflow.
[[nodiscard]] inline bool pack_rows(Form form, Shape shape, std::uint32_t physical_rows,
                                    std::span<std::byte> slab, std::span<const std::uint16_t> source,
                                    std::span<const std::uint32_t> destinations) {
    if (form != Form::int8_token && form != Form::e4m3_e8m0_g32 && form != Form::nvfp4_g16_row) return false;
    const auto layout = plane_layout(form, shape, physical_rows);
    if (!layout || slab.size() < layout->bytes ||
        (form != Form::e4m3_e8m0_g32 && reinterpret_cast<std::uintptr_t>(slab.data()) % alignof(float) != 0U))
        return false;
    const auto width = std::uint64_t{shape.kv_heads} * shape.head_dim;
    if (destinations.size() > source.size() / width || destinations.size() * width != source.size()) return false;
    for (std::size_t i = 0; i < destinations.size(); ++i) {
        const auto previous = destinations.first(i);
        if (destinations[i] >= physical_rows || std::ranges::find(previous, destinations[i]) != previous.end())
            return false;
    }
    const int rounding = std::fegetround();
    if (rounding == -1 || (rounding != FE_TONEAREST && std::fesetround(FE_TONEAREST) != 0)) return false;
    const bool ok = form == Form::int8_token
                        ? detail::pack_rows<Form::int8_token>(*layout, slab.data(), source, destinations)
                    : form == Form::e4m3_e8m0_g32
                        ? detail::pack_rows<Form::e4m3_e8m0_g32>(*layout, slab.data(), source, destinations)
                        : detail::pack_rows<Form::nvfp4_g16_row>(*layout, slab.data(), source, destinations);
    if (rounding != FE_TONEAREST) std::fesetround(rounding);
    return ok;
}

} // namespace strix::kv::row_codec

#undef STRIX_KV_CODEC_HD
