#pragma once

#include "strix/moe_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::moe_core::expert_tiles {

inline std::uint64_t checked_add(
    std::uint64_t left,
    std::uint64_t right) {
    if (right >
        std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(
            "MoE route addition overflow");
    }
    return left + right;
}

inline std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right) {
    if (left != 0 &&
        right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error("MoE route byte calculation overflow");
    }
    return left * right;
}

inline std::uint32_t largest_supported_chunk(std::uint64_t remaining) {
    if (remaining >= 8) return 8;
    if (remaining >= 4) return 4;
    if (remaining >= 2) return 2;
    if (remaining >= 1) return 1;
    return 0;
}

inline void validate_tile_capacities(std::span<const std::uint32_t> capacities) {
    if (capacities.empty() || capacities.front() == 0 ||
        std::adjacent_find(capacities.begin(), capacities.end(),
                           std::greater_equal<>{}) != capacities.end()) {
        throw std::invalid_argument(
            "MoE padded tile heights must be positive and strictly increasing");
    }
}

template <typename ExpertBytes>
MoeExpertExecutionPlan plan_tiles_from_offsets(
    std::span<const std::uint64_t> offsets,
    std::span<const std::uint32_t> capacities, ExpertBytes expert_bytes) {
    MoeExpertExecutionPlan plan;
    plan.assignments = offsets.back();
    plan.direct_weight_traversals = plan.assignments;

    for (std::size_t expert = 0; expert + 1 < offsets.size(); ++expert) {
        auto offset = offsets[expert];
        auto remaining = offsets[expert + 1] - offset;
        const auto bytes = expert_bytes(expert);
        plan.direct_weight_bytes = checked_add(
            plan.direct_weight_bytes, checked_mul(remaining, bytes));

        while (remaining != 0) {
            const auto tile_rows = capacities.empty()
                ? largest_supported_chunk(remaining)
                : *std::lower_bound(capacities.begin(), capacities.end(),
                    std::min<std::uint64_t>(remaining, capacities.back()));
            const auto rows = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(remaining, tile_rows));
            plan.batches.push_back({static_cast<std::uint32_t>(expert), offset, rows, tile_rows});
            plan.grouped_weight_bytes = checked_add(plan.grouped_weight_bytes, bytes);
            offset += rows;
            remaining -= rows;
        }
    }

    plan.expert_batches = static_cast<std::uint64_t>(plan.batches.size());
    plan.grouped_weight_traversals = plan.expert_batches;
    plan.grouped_weight_bytes_saved = plan.direct_weight_bytes - plan.grouped_weight_bytes;
    return plan;
}

}  // namespace strix::moe_core::expert_tiles

// Expert tile assignment plan. See src/core/NOTICE.md for attribution.
// tiles[0..max_ctas) expert id (kEmpty unused), tiles[max_ctas..2*max_ctas) row_end (exclusive,
// absolute padded row, valid rows only), tiles[2*max_ctas] live count. Order: expert asc, assignment asc.
// Docs: wave4/merge/moeport-SPEC.md
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ETP_HD __host__ __device__
#else
#define STRIX_ETP_HD
#endif

namespace strix::moe_core::expert_tile_plan {

inline constexpr unsigned kEmpty = 0xffffffffu;

struct Plan {
    unsigned max_ctas;
    unsigned tile;
    unsigned rows;  // padded assignment rows = max_ctas * tile
};

// Rows per expert tile, reference tile table: <=16 / <=64 / larger.
STRIX_ETP_HD constexpr unsigned tile_rows(unsigned assignments_per_expert_max) {
    return assignments_per_expert_max <= 16u ? 16u : (assignments_per_expert_max <= 64u ? 64u : 128u);
}

// Plan tile of a launch of `rows` tokens: the 16-row tile once the routed mean per expert (ceil(rows top_k / experts)) is
// at most 16, whatever the per-expert bound, else tile_rows(rows). An expert holding more rows takes several 16-row tiles
// (plan_for bounds them); the tile only groups rows, every row keeps its bits. The bound alone (an expert takes at most
// one assignment per token) gives 64-row tiles at 64 tokens, where 128 experts x top-8 hold 4 rows on average.
STRIX_ETP_HD constexpr unsigned routed_tile_rows(unsigned rows, unsigned top_k, unsigned experts) {
    if (experts != 0u && top_k != 0u && rows != 0u &&
        (static_cast<unsigned long long>(rows) * top_k + experts - 1u) / experts <= 16u)
        return 16u;
    return tile_rows(rows);
}

// Upper bound on tiles: sum_e ceil(c_e / tile) <= floor(A / tile) + min(E, A).
STRIX_ETP_HD constexpr Plan plan_for(unsigned rows, unsigned top_k, unsigned experts, unsigned tile) {
    const unsigned assignments = rows * top_k;
    const unsigned busy = experts < assignments ? experts : assignments;
    const unsigned max_ctas = tile == 0u ? 0u : assignments / tile + busy;
    return Plan{max_ctas, tile, max_ctas * tile};
}

STRIX_ETP_HD constexpr unsigned tiles_len(Plan p) { return 2u * p.max_ctas + 1u; }

// ids: rows*top_k expert ids (out-of-range ids are skipped). tiles: tiles_len(p).
// sorted_assignment: p.rows entries, assignment index (row*top_k + k) or kEmpty.
inline void build_host(const int* ids, unsigned rows, unsigned top_k, unsigned experts, Plan p,
                       unsigned* tiles, unsigned* sorted_assignment) {
    const unsigned assignments = rows * top_k;
    for (unsigned i = 0; i < p.rows; ++i) sorted_assignment[i] = kEmpty;
    for (unsigned t = 0; t < p.max_ctas; ++t) {
        tiles[t] = kEmpty;
        tiles[p.max_ctas + t] = 0u;
    }
    unsigned base = 0u;
    unsigned live = 0u;
    for (unsigned e = 0; e < experts; ++e) {
        unsigned n = 0u;
        for (unsigned a = 0; a < assignments; ++a) {
            if (ids[a] >= 0 && static_cast<unsigned>(ids[a]) == e) sorted_assignment[base + n++] = a;
        }
        const unsigned count_tiles = (n + p.tile - 1u) / p.tile;
        for (unsigned t = 0; t < count_tiles; ++t) {
            tiles[live + t] = e;
            const unsigned end = base + (t + 1u) * p.tile;
            tiles[p.max_ctas + live + t] = end < base + n ? end : base + n;
        }
        live += count_tiles;
        base += count_tiles * p.tile;
    }
    tiles[2u * p.max_ctas] = live;
}

}  // namespace strix::moe_core::expert_tile_plan
