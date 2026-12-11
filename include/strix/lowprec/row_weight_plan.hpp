#pragma once

#include "strix/lowprec/contract.hpp"
#include "strix/split_k_policy.hpp"

#include <cstddef>
#include <limits>

namespace strix::lowprec {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROW_WEIGHT_HD __host__ __device__
#else
#define STRIX_ROW_WEIGHT_HD
#endif

enum class RowWeightEpilogue { raw, bf16_softcap, bf16, pick };

struct RowWeightRange {
    std::size_t first{}, end{};
};

// The same ordered K partitions for head, projections and drafter. A split
// count changes arithmetic and is part of the execution identity.
struct RowWeightPlan {
    std::size_t m{}, n{}, k{}, splits{}, scratch_bytes{};
    constexpr bool operator==(const RowWeightPlan&) const = default;
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return splits != 0U; }

    [[nodiscard]] STRIX_ROW_WEIGHT_HD constexpr RowWeightRange range(std::size_t split) const noexcept {
        const auto chunk = k / splits;
        const auto extra = k % splits;
        const auto first = split * chunk + (split < extra ? split : extra);
        return {first, first + chunk + (split < extra ? 1U : 0U)};
    }
};

#undef STRIX_ROW_WEIGHT_HD

[[nodiscard]] constexpr RowWeightPlan row_weight_plan(std::size_t m, std::size_t n, std::size_t k,
                                                       std::size_t splits = 1U) noexcept {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (m == 0U || n == 0U || k == 0U || splits == 0U || splits > k || m > max / n) return {};
    if (splits == 1U) return {m, n, k, splits, 0U};
    const auto cells = m * n;
    if (cells > max / sizeof(float) / splits) return {};
    return {m, n, k, splits, cells * splits * sizeof(float)};
}

// A caller with a measured target supplies it for the admitted row and
// shape regime. The existing split geometry policy converts it to a factor.
[[nodiscard]] constexpr RowWeightPlan calibrated_row_weight_plan(
    std::size_t m, std::uint32_t n, std::uint32_t k, std::uint32_t target, split_k::Geometry geometry) noexcept {
    if (target == 0U) return row_weight_plan(m, n, k);
    if (geometry.tile_out == 0U || geometry.tiles_per_block == 0U || geometry.chunk_in == 0U) return {};
    // The incumbent factor uses unsigned round-up additions.
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    const auto tiles = n / geometry.tile_out;
    if (tiles > max - (geometry.tiles_per_block - 1U)) return {};
    const auto groups = (tiles + geometry.tiles_per_block - 1U) / geometry.tiles_per_block;
    if (target > max - groups / 2U) return {};
    return row_weight_plan(m, n, k, split_k::factor(target, n, k, geometry));
}

} // namespace strix::lowprec
