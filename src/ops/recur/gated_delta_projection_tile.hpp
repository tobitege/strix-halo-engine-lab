#pragma once

#include <cstdint>
#include <optional>

namespace strix::ops::recur::gdn_projection_tile {

// The scan can publish history from the projection tile's retained halo.
// An explicit projection setting still controls whether the halo exists.
[[nodiscard]] constexpr bool projection_requested(std::optional<bool> projection, bool scan_history) noexcept {
    return projection.value_or(scan_history);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_TILE_HD __host__ __device__
#else
#define STRIX_GDN_TILE_HD
#endif

// First three rows wait for the preceding tile. Retain the last four rows
// for the next tile and for the persistent convolution history.
constexpr unsigned rows = 128U;
constexpr unsigned carry = 3U;
constexpr unsigned tail = 4U;
constexpr unsigned slots = carry + tail;

STRIX_GDN_TILE_HD constexpr std::uint32_t count(std::uint32_t total) {
    return total / rows + (total % rows != 0U);
}

STRIX_GDN_TILE_HD constexpr unsigned size(std::uint32_t total, std::uint32_t first) {
    return total - first < rows ? total - first : rows;
}

STRIX_GDN_TILE_HD constexpr unsigned tail_start(unsigned tile_rows) {
    return tile_rows < tail ? 0U : tile_rows - tail;
}

STRIX_GDN_TILE_HD constexpr unsigned edge_row(unsigned tile_rows, unsigned slot) {
    const unsigned row = slot < carry ? slot : tail_start(tile_rows) + slot - carry;
    return slot >= carry && row < carry ? tile_rows : row;
}

STRIX_GDN_TILE_HD constexpr std::uint64_t edge_index(std::uint32_t total, std::uint32_t row) {
    const unsigned local = row % rows;
    const unsigned tile_rows = size(total, row - local);
    return static_cast<std::uint64_t>(row / rows) * slots +
        (local < carry ? local : carry + local - tail_start(tile_rows));
}

#undef STRIX_GDN_TILE_HD

}  // namespace strix::ops::recur::gdn_projection_tile
