#pragma once

#include "strix/lowprec/row_weight.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace strix::core::dense_prefill {

namespace lp = lowprec;

inline constexpr std::string_view kRowE4m3F32 = "dense-row-e4m3-tall-f32@1";
inline constexpr std::string_view kRowE4m3Bf16 = "dense-row-e4m3-tall-bf16@1";

// Inputs share the same logical layout: A is M x K, B is N x K. The
// epilogue multiplies the dot by sA and then sB, with separate FP32 roundings.
constexpr lp::GemmQContract row_e4m3_contract(lp::Format output) noexcept {
    return {lp::e4m3_row_weight, lp::e4m3_row_weight, lp::Accumulate::fp32, lp::Rounding::nearest_even_saturate, output};
}

constexpr bool is_row_e4m3(const lp::Resolution<lp::GemmQContract>& route) noexcept {
    const auto output = route.candidate.contract.output;
    return route.body == lp::Body::native && route.candidate.matrix == lp::MatrixClass::fp8_e4m3 &&
           route.candidate.minimum_tier != lp::Tier::exact &&
           route.candidate.contract == row_e4m3_contract(output) &&
           ((output == lp::Format::fp32 && route.identity() == kRowE4m3F32) ||
            (output == lp::Format::bf16 && route.identity() == kRowE4m3Bf16));
}

// Native tall-tile derived image. The permutation is local to each 128
// columns. Canonical E4M3 storage uses logical column order.
inline constexpr unsigned kE4m3TileK = 128U;
constexpr std::size_t row_e4m3_padded_k(std::size_t k) noexcept {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    return k <= max - (kE4m3TileK - 1U) ? (k + kE4m3TileK - 1U) / kE4m3TileK * kE4m3TileK : 0U;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned row_e4m3_logical_column(unsigned packed) noexcept {
    const unsigned block = packed / kE4m3TileK * kE4m3TileK;
    const unsigned local = packed % kE4m3TileK;
    return block + 16U * ((local % 32U) / 4U) + 2U * (local / 32U) +
           8U * ((local % 4U) / 2U) + local % 2U;
}

// Activation scale = RNE(amax / 448) with a minimum positive normal FP32 scale.
// Empty magnitude uses one. The pack divides by this scale, rounds to
// finite E4M3 with ties to even, and fills K padding with positive zero.
// B uses the canonical row-weight encoder and is only rearranged for the tile.
inline constexpr float kE4m3Maximum = 448.0F;
inline constexpr float kE4m3MinimumScale = std::numeric_limits<float>::min();

}  // namespace strix::core::dense_prefill
