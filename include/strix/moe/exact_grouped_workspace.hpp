#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strix::moe_core {

// Rows of one grouped chunk at most (the workspace budget may fit fewer: ExactGroupedGeometry::fit). Each chunk
// decodes every touched expert's weights once per output strip, so fewer, longer chunks amortise that decode over
// more (row, slot) pairs; rows are independent, so the chunking never changes a value. Measured (k-exactpf t2,
// gfx1151, Qwen4 geometry, 8192 rows, grouped == serial bytes in every arm): 1024 -> 361-375 ms per MoE layer,
// 2048 -> 301-307, 4096 -> 272-275, 8192 -> 260-264. Scratch is 98,336 bytes per Qwen4 row (8192 rows: 806 MB).
inline constexpr std::uint32_t exact_grouped_max_chunk_rows = 8192U;
// (row, slot) pairs of one chunk at most: the grouped activation launch carries one pair per grid row (y), and the
// 8192-row x top-8 chunk (65,536 pairs) is the measured one; a larger top_k fits fewer rows per chunk.
inline constexpr std::uint64_t exact_grouped_max_pairs = 65536U;
inline constexpr std::uint64_t exact_grouped_workspace_alignment = 256U;

// LDS plan of the exact grouped projection's staged strip trait: a block's `outputs` x width FP32 weight strip,
// decoded once per block instead of once per pair tile. Bytes of dynamic LDS, or 0 = keep the per-tile decode
// (strip over the budget, which keeps 4 blocks of 4 waves per 128 KiB WGP).
inline constexpr std::uint64_t exact_grouped_strip_lds_budget = 32768U;
[[nodiscard]] constexpr std::uint64_t exact_grouped_strip_lds_bytes(std::uint64_t width, std::uint64_t outputs) {
    if (!width || !outputs || width > exact_grouped_strip_lds_budget || outputs > exact_grouped_strip_lds_budget) return 0U;
    const auto bytes = width * outputs * 4U;
    return bytes <= exact_grouped_strip_lds_budget ? bytes : 0U;
}
// Waves per block of that projection. A strip over half the budget bounds the blocks a 128 KiB WGP holds (4 at the
// full 32 KiB budget), so such a block carries 8 waves, each its own pair tiles of the block's expert over the shared
// strip: 8 resident waves per SIMD instead of 4 for the same LDS. A smaller or no strip leaves residency to the
// registers and keeps 4. Scheduling only: every dot keeps its leaves and tree.
inline constexpr std::uint32_t exact_grouped_waves_narrow = 4U, exact_grouped_waves_wide = 8U;
[[nodiscard]] constexpr std::uint32_t exact_grouped_block_waves(std::uint64_t strip_bytes) {
    return strip_bytes * 2U > exact_grouped_strip_lds_budget ? exact_grouped_waves_wide : exact_grouped_waves_narrow;
}

// Tile trait of the exact grouped projection. The exact dot contract is unchanged: 256 leaves, leaf t sums
// features t + 256 m (m ascending) as acc + a * w from +0, then the fixed tree value(t, h) = value(t, 2h) + value(t + h, 2h)
// for h = 128, 64, .., 1 (lower residue first). That tree is a complete binary tree whose depth-first leaf order is
// bitrev8(t), so one thread can evaluate a whole dot as a depth-first walk: leaves in bitrev8 order, each merged by a
// binary counter (left sibling + right sibling), with at most 8 pending partials. Every add and every FMA sees the same
// operands in the same order as the wave form, so the bits are the same; the walk only lets a thread own whole outputs,
// which turns the projection into a register-tiled GEMM (exact_tile_* below, the HIP body in hip_moe_exact_grouped.inc).
// Operands are stored in the walk's order: position(f) = bitrev8(f mod 256) * M + f / 256 (M = width / 256), so the
// leaves of one slab (consecutive depth-first leaves) are contiguous.
// Slab plan: a slab is 64 operand positions for every M, i.e. 64 / M consecutive depth-first leaves (an
// in-slab tree of log2(64 / M) levels, recursive halves) and 256 M / 64 slabs merged by the binary counter
// (8 - log2(64 / M) levels). Any split of the depth-first walk evaluates the same adds on the same operands, so the slab
// size is a schedule choice only; the live state stays 9 values per output (8 tree levels + the leaf). The narrow plan
// (8 leaves = 8 M positions per slab, the first tile form) is kept as the off switch; for M = 8 both plans coincide.
inline constexpr std::uint32_t exact_tile_leaves = 256U;
inline constexpr std::uint32_t exact_tile_slab_positions = 64U;   // wide plan: positions per slab, every M
inline constexpr std::uint32_t exact_tile_narrow_slab_leaves = 8U;
inline constexpr std::uint32_t exact_tile_pairs = 64U;           // (row, slot) pairs per block tile
inline constexpr std::uint32_t exact_tile_outputs = 64U;         // outputs per block tile
inline constexpr std::uint32_t exact_tile_threads = 256U;        // 16 x 16 threads, each 4 pairs x 4 outputs
inline constexpr std::uint32_t exact_tile_max_terms = 8U;        // M <= 8: two FP32 slabs of 64 x 64 fit 32 KiB LDS

// Leaves per slab of an M-term dot (M = 1, 2, 4 or 8): 64 / M (wide) or 8 (narrow).
[[nodiscard]] constexpr std::uint32_t exact_tile_slab_leaves(std::uint32_t terms, bool wide) {
    return wide ? exact_tile_slab_positions / terms : exact_tile_narrow_slab_leaves;
}
[[nodiscard]] constexpr std::uint32_t exact_tile_slabs(std::uint32_t terms, bool wide) {
    return exact_tile_leaves / exact_tile_slab_leaves(terms, wide);
}
// log2 of a power of two (counter levels of the outer merge, in-slab tree depth).
[[nodiscard]] constexpr std::uint32_t exact_tile_log2(std::uint32_t n) {
    std::uint32_t l = 0;
    while ((1U << l) < n) ++l;
    return l;
}

[[nodiscard]] constexpr std::uint32_t exact_tile_bitrev8(std::uint32_t t) {
    std::uint32_t r = 0;
    for (std::uint32_t b = 0; b < 8U; ++b) r |= ((t >> b) & 1U) << (7U - b);
    return r;
}
// Stored position of feature f in a width-wide operand row (width % 256 == 0).
[[nodiscard]] constexpr std::uint32_t exact_tile_position(std::uint32_t feature, std::uint32_t width) {
    return exact_tile_bitrev8(feature % exact_tile_leaves) * (width / exact_tile_leaves) + feature / exact_tile_leaves;
}
// Feature stored at position p (inverse of exact_tile_position).
[[nodiscard]] constexpr std::uint32_t exact_tile_feature(std::uint32_t position, std::uint32_t width) {
    const auto terms = width / exact_tile_leaves;
    return exact_tile_bitrev8(position / terms) + exact_tile_leaves * (position % terms);
}
// Width of a dot the tile body evaluates: whole leaves of M = 2, 4 or 8 terms (the compiled leaf chains: the chain is
// unrolled so its LDS operand loads overlap the FMAs). Other widths keep the wave form.
[[nodiscard]] constexpr bool exact_tile_width(std::uint64_t width) {
    const auto terms = width / exact_tile_leaves;
    return width % exact_tile_leaves == 0U && (terms == 2U || terms == 4U || terms == 8U);
}
// Whole routed chain on the tile trait: hidden -> gate/up (outputs intermediate, stored at tile positions of the
// intermediate width so the activation is elementwise and down reads contiguous slabs) -> down (outputs hidden).
[[nodiscard]] constexpr bool exact_tile_chain(std::uint64_t hidden, std::uint64_t intermediate) {
    return exact_tile_width(hidden) && exact_tile_width(intermediate) && hidden % exact_tile_outputs == 0U &&
           intermediate % exact_tile_outputs == 0U;
}
// A 64-pair tile pays for 64 pairs whatever an expert holds, so short steps (decode / draft windows: a few pairs per
// expert) stay on the wave form (4-pair tiles). The tile form runs when the step averages at least this many (row, slot)
// pairs per expert (measured crossover: rows sweep).
inline constexpr std::uint64_t exact_tile_min_pairs_per_expert = 32U;
[[nodiscard]] constexpr bool exact_tile_step(std::uint64_t pairs, std::uint64_t experts) {
    return experts != 0U && pairs >= exact_tile_min_pairs_per_expert * experts;
}
// Dynamic LDS of one tile block: the activation and weight slabs, 64 pairs (outputs) x slab positions FP32 each.
[[nodiscard]] constexpr std::uint64_t exact_tile_lds_bytes(std::uint64_t width, bool wide) {
    const auto terms = static_cast<std::uint32_t>(width / exact_tile_leaves);
    return 2U * exact_tile_pairs * exact_tile_slab_leaves(terms, wide) * terms * 4U;
}

// Lane partition of the exact grouped expert scan (one wave of `lanes` lanes): lane l owns the contiguous experts
// [first, last). The ranges tile [0, experts) in lane order, so a lane-sum scan followed by each lane's own prefix walk
// gives the serial walk's offsets (integer sums: any grouping is exact).
struct ExactGroupedScanRange {
    std::uint32_t first = 0, last = 0;
};
[[nodiscard]] constexpr ExactGroupedScanRange exact_grouped_scan_range(std::uint32_t experts, std::uint32_t lane,
    std::uint32_t lanes = 32U) {
    const auto span = lanes ? experts / lanes + (experts % lanes != 0U) : experts;
    const auto first = static_cast<std::uint64_t>(lane) * span < experts ? lane * span : experts;
    return {first, experts - first > span ? first + span : experts};
}

struct ExactGroupedWorkspace {
    std::uint32_t chunk_rows = 0;
    std::uint64_t bytes = 0;
    bool operator==(const ExactGroupedWorkspace&) const = default;
};

struct ExactGroupedGeometry {
    std::uint64_t hidden, intermediate, experts, top_k;

    // Four header words, two expert arrays and E+1 offsets. Each pair holds
    // a list index, FP32 gate/up slots, and FP32 down dots.
    [[nodiscard]] std::uint64_t fixed_bytes() const { return multiply(4U, add(multiply(3U, experts), 5U)); }
    [[nodiscard]] std::uint64_t row_bytes() const {
        return multiply(multiply(4U, top_k), add(add(1U, multiply(2U, intermediate)), hidden));
    }
    [[nodiscard]] std::uint64_t bytes(std::uint32_t rows) const { return add(fixed_bytes(), multiply(rows, row_bytes())); }

    // The scratch is one aligned slice after the other arena allocations.
    // Dense descriptors have no routed pairs. A routed plan with zero fitted
    // rows needs a larger budget or a smaller prefill arena.
    [[nodiscard]] ExactGroupedWorkspace fit(std::uint32_t rows, std::uint64_t available,
        std::uint64_t alignment = exact_grouped_workspace_alignment) const {
        if (!top_k || !rows) return {};
        if (!hidden || !intermediate || top_k > experts || alignment < exact_grouped_workspace_alignment ||
            alignment % exact_grouped_workspace_alignment)
            throw std::invalid_argument("exact grouped MoE workspace geometry or alignment");
        const auto limit = available / alignment * alignment;
        const auto fixed = fixed_bytes();
        if (limit <= fixed) return {};
        const auto fitted = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::min<std::uint64_t>(std::min(rows, exact_grouped_max_chunk_rows), exact_grouped_max_pairs / top_k),
            (limit - fixed) / row_bytes()));
        if (!fitted) return {};
        const auto payload = bytes(fitted);
        return {fitted, (payload / alignment + (payload % alignment != 0U)) * alignment};
    }

private:
    [[nodiscard]] static std::uint64_t add(std::uint64_t a, std::uint64_t b) {
        if (b > UINT64_MAX - a) throw std::overflow_error("exact grouped MoE workspace overflow");
        return a + b;
    }
    [[nodiscard]] static std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
        if (b && a > UINT64_MAX / b) throw std::overflow_error("exact grouped MoE workspace overflow");
        return a * b;
    }
};

} // namespace strix::moe_core
