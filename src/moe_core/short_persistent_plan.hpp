#pragma once

// Work plan of the persistent trait of the short grouped decode kernel (hip_microscaled_wmma.hpp, Short schedule).
// A work item is one (expert tile, 128-column panel); items are numbered expert-major, item = tile * panels + panel,
// the order of the one-CTA-per-item grid. The trait launches fewer CTAs than items and each CTA walks
// item = cta + i * width. Every output is still produced by one wave over ascending K, so the plan moves work between
// CTAs only: results are bit-identical to the one-CTA-per-item grid for every width.

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SHORT_PERSIST_HD __host__ __device__
#else
#define STRIX_SHORT_PERSIST_HD
#endif

namespace strix::moe_core::short_persistent {

inline constexpr unsigned kMaxCtasPerCu = 16U;  // 4-wave CTAs: 64 waves per WGP pair of CUs at most
inline constexpr unsigned kMaxDepth = 2U;       // K64 stages in flight per lane
inline constexpr unsigned kAutoDepth = 0U;      // depth chosen per launch by resolve_depth
// Auto takes one stage at every row count: with the straight-line one-stage body (c1_h1e) two stages tie at r1 and
// lose at r2 (fixture c1h1e-abba). 0 = no row count selects two stages; STRIX_HIP_MOE_SHORT_DEPTH=2 still forces it.
inline constexpr unsigned kAutoDepthMaxRows = 0U;

struct Config {
    unsigned ctas_per_cu = 0U;  // 0: off, the one-CTA-per-item grid
    unsigned depth = 1U;        // 1: incumbent single-stage lookahead; kAutoDepth: by rows per expert

    [[nodiscard]] constexpr bool persistent() const noexcept { return ctas_per_cu != 0U; }
    [[nodiscard]] constexpr bool valid() const noexcept {
        return ctas_per_cu <= kMaxCtasPerCu && depth <= kMaxDepth;
    }
};

// Host: stage depth of one launch. A forced depth wins; auto keeps two K64 stages in flight only when every expert
// tile holds at most kAutoDepthMaxRows rows. Depth moves loads only, never the accumulation order: bits unchanged.
[[nodiscard]] constexpr unsigned resolve_depth(unsigned depth, unsigned max_tile_rows) noexcept {
    if (depth != kAutoDepth) return depth;
    return max_tile_rows != 0U && max_tile_rows <= kAutoDepthMaxRows ? 2U : 1U;
}

// Host: CTAs to launch for a grid that must be able to cover capacity_items (panels x capacity tiles).
[[nodiscard]] constexpr unsigned launch_width(unsigned capacity_items, unsigned compute_units,
                                              unsigned ctas_per_cu) noexcept {
    if (ctas_per_cu == 0U || compute_units == 0U) return capacity_items;
    const auto slots = std::uint64_t{compute_units} * ctas_per_cu;
    return slots < capacity_items ? static_cast<unsigned>(slots) : capacity_items;
}

// Device: live items of this launch. The device tile count is bounded by the capacity the grid was sized for.
[[nodiscard]] STRIX_SHORT_PERSIST_HD constexpr unsigned live_items(unsigned live_tiles, unsigned capacity_tiles,
                                                                   unsigned panels) noexcept {
    const unsigned tiles = live_tiles < capacity_tiles ? live_tiles : capacity_tiles;
    return tiles * panels;
}

// Device: CTAs that take part, so that every taking CTA owns rounds or rounds - 1 items (no last-wave tail).
// rounds = ceil(items / launched); width = ceil(items / rounds) <= launched. The rest leave at once.
[[nodiscard]] STRIX_SHORT_PERSIST_HD constexpr unsigned balanced_width(unsigned items, unsigned launched) noexcept {
    if (items == 0U || launched == 0U) return 0U;
    const unsigned rounds = items / launched + (items % launched != 0U ? 1U : 0U);
    return items / rounds + (items % rounds != 0U ? 1U : 0U);
}

}  // namespace strix::moe_core::short_persistent
