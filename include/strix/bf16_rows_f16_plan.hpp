#pragma once

#include <cstdint>
#include <limits>

// Backend-neutral plan of a group of BF16-weight projections that share one BF16 row panel, run as one launch of the
// shared FP16 tall GEMM (src/core/f16_dense_tall.hpp through the src/core/bf16_rows_f16.hpp policy). Up to kMaxSegments
// weight matrices are concatenated along the outputs ([key | value] for a PLE pair); every 16-tile CTA column (256
// outputs) lies inside one segment, so the segment of a CTA is uniform and no column tile is dead. Plain data and
// integer rules only, so admission and the segment map are checked on a host.
namespace strix::bf16_rows_f16 {

inline constexpr unsigned kMaxSegments = 2U;
inline constexpr unsigned kTileOutputs = 16U;      // one WMMA column tile
inline constexpr unsigned kBlockTiles = 16U;       // column tiles per CTA (core<16>)
inline constexpr unsigned kBlockRows = 128U;       // rows per CTA (f16_dense_tall::kRows)
inline constexpr unsigned kWidthMultiple = 128U;   // f16_dense_tall: in % 128 == 0
inline constexpr unsigned kAlignment = 16U;        // 16-byte row and weight loads

struct Segment {
    std::uintptr_t weights = 0;     // [outputs][width] BF16, row-major
    std::uint32_t outputs = 0;
    std::uintptr_t out = 0;         // FP32 [rows][out_stride]
    std::uint32_t out_stride = 0;   // floats
};

struct Plan {
    bool ok = false;
    unsigned segments = 0;
    std::uint32_t first_tile[kMaxSegments + 1U] = {};  // segment s owns column tiles [first_tile[s], first_tile[s + 1])
    std::uint32_t tiles = 0, column_blocks = 0, row_blocks = 0;
};

struct Range {
    std::uintptr_t first = 0, last = 0;  // half-open; empty when last <= first
};

constexpr Range extent(std::uintptr_t base, std::uint32_t rows, std::uint64_t stride, std::uint64_t columns,
    unsigned bytes) noexcept {
    if (!base || !rows || !columns || !bytes || stride < columns) return {};
    const auto max_elements = (std::numeric_limits<std::uintptr_t>::max() - base) / bytes;
    const auto last_row = rows - 1U;
    if (columns > max_elements || (last_row && stride > (max_elements - columns) / last_row)) return {};
    const std::uint64_t elements = last_row * stride + columns;
    return {base, base + static_cast<std::uintptr_t>(elements * bytes)};
}
constexpr bool disjoint(Range a, Range b) noexcept {
    return a.last > a.first && b.last > b.first && (a.last <= b.first || b.last <= a.first);
}

// rows input rows of width BF16 values, row r at input + r * in_stride elements. Refuses (ok = false) anything the
// policy does not cover: widths off the core's multiple, segments off the 256-output CTA column, misaligned operands,
// outputs overlapping the input or each other, and grids beyond the launch limits.
constexpr Plan plan(std::uint32_t rows, std::uint32_t width, std::uintptr_t input, std::uint64_t in_stride,
    const Segment* segments, unsigned count) noexcept {
    Plan p{};
    if (!rows || !width || width % kWidthMultiple || !input || in_stride < width || !segments || !count ||
        count > kMaxSegments || (input | (in_stride * 2U)) % kAlignment)
        return p;
    // f16_dense_tall limit (callers check): rows * in * 4 < 2^32.
    if (std::uint64_t{rows} * width >= (std::uint64_t{1} << 30U)) return p;
    const Range in = extent(input, rows, in_stride, width, 2U);
    if (in.last <= in.first) return p;
    std::uint32_t tiles = 0;
    for (unsigned s = 0; s < count; ++s) {
        const Segment& g = segments[s];
        if (!g.weights || g.weights % kAlignment || !g.outputs || g.outputs % (kTileOutputs * kBlockTiles) ||
            g.out_stride < g.outputs || !g.out || g.out % 4U)
            return p;
        const Range out = extent(g.out, rows, g.out_stride, g.outputs, 4U);
        if (!disjoint(out, in)) return p;
        for (unsigned t = 0; t < s; ++t)
            if (!disjoint(out, extent(segments[t].out, rows, segments[t].out_stride, segments[t].outputs, 4U))) return p;
        p.first_tile[s] = tiles;
        tiles += g.outputs / kTileOutputs;
    }
    p.first_tile[count] = tiles;
    p.segments = count;
    p.tiles = tiles;
    p.column_blocks = tiles / kBlockTiles;
    p.row_blocks = (rows + kBlockRows - 1U) / kBlockRows;
    if (p.column_blocks > 65535U || p.row_blocks > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
        return Plan{};
    p.ok = true;
    return p;
}

// Segment of column tile `tile` of an admitted plan (tile < plan.tiles).
constexpr unsigned segment_of(const Plan& p, std::uint32_t tile) noexcept {
    unsigned s = 0;
    while (s + 1U < p.segments && tile >= p.first_tile[s + 1U]) ++s;
    return s;
}

}  // namespace strix::bf16_rows_f16
