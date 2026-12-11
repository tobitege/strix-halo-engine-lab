#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/attn/nvfp4_group_codec.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <concepts>

#include "strix/attn/cache_shadow.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strix::attn_core::kv_pack {

namespace codec = ::strix::kv::row_codec;

template <class T>
__device__ inline T exchange(T value, int delta) {
#if defined(__HIPCC__)
    return __shfl_xor(value, delta, 32);
#else
    return __shfl_xor_sync(0xffffffffU, value, delta);
#endif
}

__device__ inline unsigned warp_max(unsigned value) {
    for (int delta = 16; delta > 0; delta /= 2)
        value = max(value, exchange(value, delta));
    return value;
}

__device__ inline unsigned head_max(const auto& source, unsigned width) {
    unsigned maximum = 0U;
    for (unsigned i = threadIdx.x; i < width; i += 32U)
        maximum = max(maximum, codec::magnitude(source[i]));
    return warp_max(maximum);
}

using Nvfp4Rule = strix::attn::nvfp4_group::Rule;

// A source that holds the FP32 values (fp32_value) lets the FAST writers quantise them directly instead of their BF16
// rounding: the reciprocal-scale NVFP4 rule and the unit-scale E4M3 rows. BF16-only sources and every other form read
// the BF16 bits, so EXACT bytes do not change.
template <class Source>
concept Fp32Source = requires(const Source& s) { { s.fp32_value(0U) } -> std::convertible_to<float>; };

// Reciprocal-scale rule (kv-nvfp4-g16-paged16-mae-v2) for eight lanes that own the eight pairs of a group: the bytes of
// nvfp4_group::encode_4o6 of the lane values (the caller passes FP32 values or the BF16 values widened).
__device__ __forceinline__ void pack_nvfp4_pair_recip(float lo, float hi, unsigned col, std::uint8_t* codes,
                                                      std::uint8_t* scales) {
    namespace group = strix::attn::nvfp4_group;
    float maximum = fmaxf(fabsf(lo), fabsf(hi));
    for (int delta = 4; delta > 0; delta >>= 1)
        maximum = fmaxf(maximum, exchange(maximum, delta));
    auto lane = group::recip_begin({lo, hi}, maximum);
    for (int delta = 4; delta > 0; delta >>= 1) {
        lane.e6.low += exchange(lane.e6.low, delta);
        lane.e6.high += exchange(lane.e6.high, delta);
        lane.e4.low += exchange(lane.e4.low, delta);
        lane.e4.high += exchange(lane.e4.high, delta);
    }
    const auto out = group::recip_pick(lane);
    codes[col / 2U] = out.code;
    if (col % group::width == 0U) scales[col / group::width] = out.scale;
}

// Each subgroup reduces both scale errors in the codec's pair order (mae_v1, kv-nvfp4-g16-paged16-mae-v1), or writes
// the reciprocal-scale bytes (Rule::reciprocal_scale, kv-nvfp4-g16-paged16-mae-v2) on the same paged16 layout.
template <Nvfp4Rule Rule = Nvfp4Rule::mae_v1>
__device__ __forceinline__ void pack_nvfp4_pair(std::uint16_t lo, std::uint16_t hi, unsigned col,
                                               std::uint8_t* codes, std::uint8_t* scales) {
    namespace group = strix::attn::nvfp4_group;
    if constexpr (Rule == Nvfp4Rule::reciprocal_scale) {
        pack_nvfp4_pair_recip(codec::sf::u2f(unsigned{lo} << 16U), codec::sf::u2f(unsigned{hi} << 16U), col, codes,
                              scales);
        return;
    }
    unsigned maximum = max(codec::magnitude(lo), codec::magnitude(hi));
    for (int delta = 4; delta > 0; delta >>= 1)
        maximum = max(maximum, exchange(maximum, delta));
    const auto scale_bits = group::pack_scales(group::scale_candidates(codec::sf::u2f(maximum << 16U)));
    const auto scale = group::unpack_scales(scale_bits);
    const group::Pair input{codec::sf::u2f(unsigned{lo} << 16U), codec::sf::u2f(unsigned{hi} << 16U)};
    const auto low = group::quantize(input, scale.low);
    const auto high = group::quantize(input, scale.high);
    float low_error = group::error(input, low, scale.low);
    float high_error = group::error(input, high, scale.high);
    for (int delta = 4; delta > 0; delta >>= 1) {
        low_error += exchange(low_error, delta);
        high_error += exchange(high_error, delta);
    }
    const bool use_high = high_error < low_error;
    codes[col / 2U] = use_high ? high : low;
    if (col % group::width == 0U)
        scales[col / group::width] = static_cast<std::uint8_t>(use_high ? scale_bits >> 8U : scale_bits);
}

// Eight lanes own the pairs of a group. The warp writes four independent
// groups per pass and chooses the E4M3 scale after measuring reconstruction.
template <bool Write, Nvfp4Rule Rule = Nvfp4Rule::mae_v1>
__device__ void pack_paged_nvfp4(const auto& source, unsigned width, std::uint8_t* codes,
                                 std::uint8_t* scales, unsigned* failure) {
    for (unsigned start = 0; start < width; start += 64U) {
        const unsigned col = start + threadIdx.x * 2U;
        const auto lo = source[col];
        const auto hi = source[col + 1U];
        if constexpr (Write && Rule == Nvfp4Rule::reciprocal_scale && Fp32Source<decltype(source)>) {
            pack_nvfp4_pair_recip(source.fp32_value(col), source.fp32_value(col + 1U), col, codes, scales);
        } else if constexpr (Write) {
            pack_nvfp4_pair<Rule>(lo, hi, col, codes, scales);
        } else {
            if (!codec::finite(codec::magnitude(lo)) || !codec::finite(codec::magnitude(hi)))
                atomicOr(failure, 1U);
        }
    }
}

// Unit-scale E4M3 row (attn::kv_grouped_rows::Fp8Unit, kv-fp8-e4m3-unit-v1): codes[i] = e4m3 satfinite round to
// nearest even of the value (FP32 when the source holds it, else the BF16 value), no scales. The validate pass
// (Write = false) flags a non-finite input like every other form.
template <bool Write>
__device__ void pack_e4m3_unit(const auto& source, unsigned width, std::uint8_t* codes, unsigned* failure) {
    for (unsigned col = threadIdx.x * 2U; col < width; col += 64U) {
        const auto lo = source[col];
        const auto hi = source[col + 1U];
        if constexpr (Write) {
            float a = codec::sf::u2f(unsigned{lo} << 16U), b = codec::sf::u2f(unsigned{hi} << 16U);
            if constexpr (Fp32Source<decltype(source)>) {
                a = source.fp32_value(col);
                b = source.fp32_value(col + 1U);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            std::uint16_t bits;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(a), "f"(b));
#else
            using Unit = strix::attn::kv_grouped_rows::Fp8Unit;
            const auto bits = static_cast<std::uint16_t>(Unit::encode(a) | unsigned{Unit::encode(b)} << 8U);
#endif
            *reinterpret_cast<std::uint16_t*>(codes + col) = bits;
        } else {
            if (!codec::finite(codec::magnitude(lo)) || !codec::finite(codec::magnitude(hi)))
                atomicOr(failure, 1U);
        }
    }
}

template <kv::Form F, bool Write, bool Rne = false, Nvfp4Rule Rule = Nvfp4Rule::mae_v1>
__device__ void pack_head(const auto& source, unsigned width, std::uint8_t* codes,
                          std::uint8_t* scales, float* outer, unsigned* failure) {
    namespace kn = strix::attn::kv_nvfp4;
    static_assert(!Rne || (F == kv::Form::nvfp4_g16_row && Write));
    static_assert(Rule == Nvfp4Rule::mae_v1 || F == kv::Form::nvfp4_g16_paged);
    constexpr bool fp8 = F == kv::Form::e4m3_e8m0_g32;
    constexpr unsigned group = fp8 ? codec::fp8_group : codec::fp4_group;
    const unsigned lane = threadIdx.x;
    if constexpr (F == kv::Form::bf16) {
        if constexpr (Write) {
            auto* output = reinterpret_cast<std::uint16_t*>(codes);
            for (unsigned i = lane; i < width; i += 32U) output[i] = source[i];
        } else {
            for (unsigned i = lane; i < width; i += 32U)
                if (!codec::finite(codec::magnitude(source[i]))) atomicOr(failure, 1U);
        }
    } else if constexpr (F == kv::Form::nvfp4_g16_paged) {
        pack_paged_nvfp4<Write, Rule>(source, width, codes, scales, failure);
    } else if constexpr (F == kv::Form::int8_token) {
        namespace i8 = strix::attn::kv_int8_token;
        const unsigned maximum = head_max(source, width);
        if (!codec::finite(maximum)) {
            if (lane == 0U) atomicOr(failure, 1U);
            return;
        }
        if constexpr (Write) {
            const float scale = i8::scale(codec::sf::u2f(maximum << 16U));
            if (lane == 0U) *reinterpret_cast<float*>(scales) = scale;
            for (unsigned i = lane; i < width; i += 32U)
                reinterpret_cast<std::int8_t*>(codes)[i] = static_cast<std::int8_t>(
                    i8::code(codec::sf::u2f(static_cast<unsigned>(source[i]) << 16U), scale));
        }
    } else if constexpr (F == kv::Form::int4_g16) {
        namespace cs = strix::attn::cache_shadow;
        for (unsigned start = 0; start < width; start += cs::group) {
            const bool live = lane < cs::group && start + lane < width;
            const auto bits = live ? source[start + lane] : std::uint16_t{0};
            const auto maximum = warp_max(codec::magnitude(bits));
            const auto scale = cs::Int4G16::scale_bits(codec::sf::u2f(maximum << 16U));
            if (!codec::finite(maximum) || cs::half_special(scale)) {
                if (lane == 0U) atomicOr(failure, 1U);
                return;
            }
            if constexpr (Write) {
                if (lane == 0U) reinterpret_cast<std::uint16_t*>(scales)[start / cs::group] = scale;
                const float x = codec::sf::u2f(static_cast<unsigned>(bits) << 16U);
                const auto code = static_cast<unsigned>(cs::Int4G16::code(x, cs::f16_decode(scale))) & 15U;
                const auto high = exchange(code, 1);
                if (live && lane % 2U == 0U)
                    codes[(start + lane) / 2U] = static_cast<std::uint8_t>(code | high << 4U);
            }
        }
    } else {
        int outer_e = 0;
        if constexpr (!fp8) {
            const unsigned row_max = head_max(source, width);
            if (!codec::finite(row_max)) {
                if (lane == 0U) atomicOr(failure, 1U);
                return;
            }
            outer_e = Rne ? kn::rne_outer_exponent(row_max) : codec::outer_exponent<F>(row_max);
            if constexpr (Write) {
                if (lane == 0U) *outer = codec::sf::pow2f(outer_e);
            }
        }
        for (unsigned start = 0; start < width; start += group) {
            const auto left = width - start;
            const auto live = min(left, group);
            const std::uint16_t bits = lane < live ? source[start + lane] : std::uint16_t{0};
            const unsigned group_max = warp_max(codec::magnitude(bits));
            if (!codec::finite(group_max)) {
                if (lane == 0U) atomicOr(failure, 1U);
                return;
            }
            const auto exponent = codec::group_exponent<F>(group_max, outer_e);
            if constexpr (!Write) {
                if (lane == 0U) {
                    const auto largest = codec::code<F>(static_cast<std::uint16_t>(group_max), exponent + outer_e,
                                                        group_max == 0U);
                    if (!codec::finite_value<F>(largest, exponent + outer_e)) atomicOr(failure, 1U);
                }
            } else {
                const auto scale = Rne ? kn::rne_scale_code(group_max, outer_e) : codec::scale_code<F>(exponent);
                if (lane == 0U) scales[start / group] = scale;
                const unsigned code = Rne ? kn::rne_code(bits, outer_e, kn::sf::e4m3(scale))
                                         : codec::code<F>(bits, exponent + outer_e, group_max == 0U);
                if constexpr (fp8) {
                    auto* dst = codes + start;
                    if (live == group && reinterpret_cast<std::uintptr_t>(dst) % alignof(std::uint32_t) == 0U) {
                        const auto hi1 = exchange(code, 1);
                        const auto hi2 = exchange(code, 2);
                        const auto hi3 = exchange(code, 3);
                        if (lane % 4U == 0U)
                            reinterpret_cast<std::uint32_t*>(dst)[lane / 4U] = code | hi1 << 8U | hi2 << 16U | hi3 << 24U;
                    } else if (lane < live) {
                        dst[lane] = static_cast<std::uint8_t>(code);
                    }
                } else {
                    const auto high = exchange(code, 1);
                    if (lane < live && lane % 2U == 0U)
                        codes[(start + lane) / 2U] = static_cast<std::uint8_t>(code | high << 4U);
                }
            }
        }
    }
}

}  // namespace strix::attn_core::kv_pack
