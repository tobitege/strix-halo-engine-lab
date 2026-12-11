#pragma once

#include "strix/lowprec/resolver.hpp"

namespace strix::lowprec {

enum class IntegerProjection : std::uint8_t { off, w8a8, w4a8, w4a4 };

inline constexpr unsigned kIntegerProjectionGroup = 32U;
inline constexpr Candidate<GemmQContract> kBf16Projection{
    .contract = {{Format::bf16, {}}, {Format::bf16, {}}},
    .identity = "bf16-projection-v1", .minimum_tier = Tier::exact, .native_body = true,
};

[[nodiscard]] constexpr bool fits_integer_projection(std::size_t m, std::size_t n, std::size_t k) noexcept {
    return m != 0U && m <= 65535U && n != 0U && n <= 0x7fffffffU &&
           k != 0U && k <= 0x7fffffffU && k % kIntegerProjectionGroup == 0U;
}

[[nodiscard]] constexpr Operand integer_projection_operand(Format format) noexcept {
    return {format, {ScaleGranularity::group, ScaleEncoding::fp32, kIntegerProjectionGroup}};
}

[[nodiscard]] constexpr Resolution<GemmQContract> integer_projection_route(
    DeviceCaps caps, Tier tier, IntegerProjection mode) noexcept {
    constexpr std::span<const Candidate<GemmQContract>> no_qualified_candidates{};
    if (mode == IntegerProjection::off)
        return resolve(caps, tier, kBf16Projection, no_qualified_candidates);

    const bool rdna = caps.family == InstructionFamily::rdna_wmma && !caps.sparse_wmma;
    const bool cuda = caps.family == InstructionFamily::nv_mma || caps.family == InstructionFamily::nv_wgmma ||
                      caps.family == InstructionFamily::nv_blackwell;
    if (!rdna && !cuda) return {};
    if (mode != IntegerProjection::w8a8 && mode != IntegerProjection::w4a8 && mode != IntegerProjection::w4a4) return {};
    const bool a4 = mode == IntegerProjection::w4a4;
    const bool w4 = mode != IntegerProjection::w8a8;
    // Modern CUDA images expand signed nibbles into IMMA operands. RDNA uses
    // IU4 for A4 and sign-extends W4 in the IU8 body for A8.
    const auto matrix = rdna ? (a4 ? MatrixClass::iu4 : MatrixClass::iu8) : MatrixClass::int8;
    const auto id = rdna
        ? (a4 ? "w4a4-g32-iu4-v1" : w4 ? "w4a8-g32-iu8-v1" : "w8a8-g32-iu8-v1")
        : (a4 ? "w4a4-g32-imma-v1" : w4 ? "w4a8-g32-imma-v1" : "w8a8-g32-imma-v1");
    const Candidate<GemmQContract> candidate{
        .contract = {integer_projection_operand(a4 ? Format::int4 : Format::int8),
                     integer_projection_operand(w4 ? Format::int4 : Format::int8),
                     Accumulate::i32_then_fp32, Rounding::nearest_even_saturate},
        .identity = id, .matrix = matrix, .native_body = true,
    };
    return resolve_measurement(caps, tier, kBf16Projection, candidate);
}

}  // namespace strix::lowprec
