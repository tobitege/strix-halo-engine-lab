#pragma once

#include "core/resident_row_plan.hpp"

#include <array>
#include <optional>

namespace strix::core {

// A short dense group reading fixed-table SP4 rows directly from the resident image.
// SP4 weights are representable in BF16. The one-term activation determines the arithmetic identity.
inline constexpr std::string_view kSp4Mma1Identity = "sp4t-bf16-mma1-v1";
inline constexpr std::array<weight::ArithmeticId, 1> kResidentSp4ArithmeticCuda{{{kSp4Mma1Identity, 1}}};
inline constexpr unsigned kSp4Mma1MaxRows = 32U;
inline constexpr unsigned kSp4Mma1MaxProjections = 4U;

struct Sp4Mma1Projection {
    const std::uint8_t* weights{};
    float* output{};
    unsigned outputs{};
    int base{};
};

struct Sp4Mma1Rows {
    const float* input{};
    unsigned width{}, rows{};
    std::array<Sp4Mma1Projection, kSp4Mma1MaxProjections> projections{};
    unsigned count{};
};

inline bool bind_sp4_mma1_projection(Sp4Mma1Rows& group, const weight::ResidentMatrixView& matrix,
                                     unsigned outputs, float* output) {
    if (group.count >= group.projections.size() || group.width != matrix.columns ||
        group.rows > kSp4Mma1MaxRows || matrix.storage != weight::kSP4TWeightStorage ||
        !valid_resident_lowbit_rows(matrix, outputs, group.input, group.rows, output, LowBitArithmetic::f16_group_scale))
        return false;
    group.projections[group.count++] = {matrix.bytes.data(), output, outputs, matrix.outer_exponent};
    return true;
}

inline std::optional<Sp4Mma1Rows> bind_sp4_mma1_projections(
    const float* input, unsigned width, unsigned rows, std::span<const ResidentRowProjection> projections) {
    Sp4Mma1Rows group{input, width, rows};
    if (projections.empty() || !resident_list_ranges_disjoint(input, width, rows, projections)) return std::nullopt;
    for (const auto& member : projections) {
        const auto* matrix = std::get_if<weight::ResidentMatrixView>(&member.weights);
        if (!matrix || !bind_sp4_mma1_projection(group, *matrix, member.outputs, member.output)) return std::nullopt;
    }
    return group;
}

}  // namespace strix::core
