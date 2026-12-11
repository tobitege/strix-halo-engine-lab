#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "strix/numeric/f16_bits.hpp"

namespace strix::moe_core::h32 {

// Pack revision 1: a fixed diagonal sign matrix followed by the normalized
// Sylvester Hadamard matrix. Signs repeat in each contiguous K32 block.
inline constexpr std::uint32_t gguf_type = 201U;
inline constexpr std::uint32_t sign_mask = 0x6a09e667U;
inline constexpr unsigned width = 32U;
inline constexpr float norm = 0x1.6a09e6p-3F;
inline constexpr char metadata_key[] = "strix.expert_basis";
inline constexpr std::string_view version = "h32-iq4-nl-v1";

constexpr bool paired(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return gate == gguf_type && up == gguf_type && down == gguf_type;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr float sign(float value, unsigned lane) noexcept {
    return ((sign_mask >> lane) & 1U) ? -value : value;
}

// Low stages operate within each contiguous fragment. The backend supplies
// the exchange for stages that cross lanes.
template <unsigned Fragment, class Exchange>
#if defined(__HIPCC__)
__device__ inline __attribute__((always_inline))  // = __forceinline__, no runtime header
#elif defined(__CUDACC__)
__device__ __forceinline__
#else
inline
#endif
void butterfly_fragment(float (&values)[Fragment], unsigned first, Exchange exchange) {
    static_assert(Fragment && Fragment <= width && (Fragment & (Fragment - 1U)) == 0U);
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned j = 0; j < Fragment; ++j) values[j] = sign(values[j], first + j);
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned stride = 1U; stride < Fragment; stride *= 2U) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Fragment; ++j) {
            if (j & stride) continue;
            const float lo = values[j], hi = values[j + stride];
            values[j] = lo + hi;
            values[j + stride] = lo - hi;
        }
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned stride = Fragment; stride < width; stride *= 2U) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Fragment; ++j) {
            const float peer = exchange(values[j], stride / Fragment);
            values[j] = (first & stride) ? peer - values[j] : values[j] + peer;
        }
    }
    for (auto& value : values) value *= norm;
}

// Host encoder of the pack (load-time image and converter share one rule): one K32 block of input-coordinate weights is
// moved into the pack basis (sign mask, Sylvester butterfly, norm: butterfly_fragment with the whole block in one
// fragment) and quantized by the ggml IQ4_NL reference rule without importance weights (quantize_row_iq4_nl_ref, ntry 7:
// weights x^2, start scale -max/v0, 15 tried inverse scales (itry + v0)/max, least-squares scale of the best, final
// codes from 1/scale, scale stored as FP16 round-to-nearest-even). Same bytes as tools/weight/ggml_ref_quant.py
// quant_h32_iq4_nl (its sequential form). Callers compile it without FP contraction (-ffp-contract=off).
inline constexpr std::size_t block_bytes = 18U;
inline constexpr float iq4_nl_values[16] = {-127.0F, -104.0F, -83.0F, -65.0F, -49.0F, -35.0F, -22.0F, -10.0F,
                                            1.0F,    13.0F,   25.0F,  38.0F,  53.0F,  69.0F,  89.0F,  113.0F};
// ggml best_index_int8: nearest value, the lower one only when strictly nearer.
inline unsigned iq4_nl_index(float a) noexcept {
    if (a <= iq4_nl_values[0]) return 0U;
    if (a >= iq4_nl_values[15]) return 15U;
    unsigned lo = 0U, hi = 15U;
    while (hi - lo > 1U) {
        const unsigned mid = (lo + hi) / 2U;
        if (a < iq4_nl_values[mid]) hi = mid;
        else lo = mid;
    }
    return a - iq4_nl_values[hi - 1U] < iq4_nl_values[hi] - a ? hi - 1U : hi;
}
inline void quantize_iq4_nl_block(const float (&x)[width], std::uint8_t (&out)[block_bytes]) noexcept {
    float amax = 0.0F, mx = 0.0F;
    for (const float v : x) {
        const float a = v < 0.0F ? -v : v;
        if (a > amax) { amax = a; mx = v; }
    }
    float d = 0.0F;
    if (amax >= 1e-15F) {
        const auto fit = [&](float inv, float& sqx, float& sq2) {
            sqx = 0.0F; sq2 = 0.0F;
            for (const float v : x) {
                const float q = iq4_nl_values[iq4_nl_index(inv * v)];
                const float w = v * v;
                const float wq = w * q;
                const float wqx = wq * v, wqq = wq * q;
                sqx += wqx; sq2 += wqq;
            }
        };
        float sqx = 0.0F, sq2 = 0.0F;
        const float d0 = -mx / iq4_nl_values[0];
        fit(1.0F / d0, sqx, sq2);
        d = sq2 > 0.0F ? sqx / sq2 : 0.0F;
        float best = d * sqx;
        for (int itry = -7; itry <= 7; ++itry) {
            fit((static_cast<float>(itry) + iq4_nl_values[0]) / mx, sqx, sq2);
            const float lhs = sqx * sqx, rhs = best * sq2;
            if (sq2 > 0.0F && lhs > rhs) { d = sqx / sq2; best = d * sqx; }
        }
    }
    const float inv = d != 0.0F ? 1.0F / d : 0.0F;
    const std::uint16_t bits = numeric::f16_bits::f32_to_f16_bits(d);
    out[0] = static_cast<std::uint8_t>(bits & 0xffU);
    out[1] = static_cast<std::uint8_t>(bits >> 8U);
    for (unsigned j = 0; j < 16U; ++j)
        out[2U + j] = static_cast<std::uint8_t>(iq4_nl_index(inv * x[j]) | (iq4_nl_index(inv * x[16U + j]) << 4U));
}
// One block of input-coordinate weights -> one 18-byte H32 IQ4_NL block.
inline void encode_block(const float (&input)[width], std::uint8_t (&out)[block_bytes]) noexcept {
    // The operations of butterfly_fragment<width> (the whole block in one fragment) in the same order: signs, in-place
    // stages of stride 1..16, norm (that template is device-only under HIP; this one is host code).
    float v[width];
    for (unsigned j = 0; j < width; ++j) v[j] = sign(input[j], j);
    for (unsigned stride = 1U; stride < width; stride *= 2U)
        for (unsigned j = 0; j < width; ++j) {
            if (j & stride) continue;
            const float lo = v[j], hi = v[j + stride];
            v[j] = lo + hi;
            v[j + stride] = lo - hi;
        }
    for (auto& value : v) value *= norm;
    quantize_iq4_nl_block(v, out);
}

} // namespace strix::moe_core::h32
