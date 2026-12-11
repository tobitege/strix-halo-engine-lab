#pragma once

#include "strix/attn/prepared_lanes.hpp"
#include "strix/exec/cuda_width_band.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DECODE_PLAN_HD __host__ __device__
#else
#define STRIX_DECODE_PLAN_HD
#endif

namespace strix::attn {

struct DecodeRequestTile {
    unsigned first_row = 0;
    unsigned live_rows = 0;
};

// Each band has a stable upper bound for launches cached on a graph. The
// split kernel still uses each replayed window's actual visible key count.
inline constexpr unsigned kDecodeSplitMinKeys = 512U;
inline constexpr unsigned kDecodeShortMaxKeys = exec::kCudaDecodeShortMaxKeys;
inline constexpr unsigned kDecodeMediumMaxKeys = exec::kCudaDecodeMediumMaxKeys;

struct DecodeRequestShape {
    unsigned num_reqs = 0;
    unsigned max_q_len = 0;
    unsigned four_row_tiles = 0;
    unsigned last_key = 0; // maximum exclusive end among host-known windows, zero if unknown

    static constexpr unsigned fallback_rows = 4;
    static constexpr unsigned max_packed_rows = 8;

    constexpr void add(unsigned rows, unsigned position = UINT32_MAX) {
        if (rows == 0U) return;
        ++num_reqs;
        if (rows > max_q_len) max_q_len = rows;
        four_row_tiles += 1U + (rows - 1U) / fallback_rows;
        if (position != UINT32_MAX) {
            const auto end = position > UINT32_MAX - rows ? UINT32_MAX : position + rows;
            if (end > last_key) last_key = end;
        }
    }

    [[nodiscard]] STRIX_DECODE_PLAN_HD constexpr unsigned partial_rows(unsigned width) const {
        const auto bound = std::uint64_t{num_reqs} * max_q_len;
        return bound < width ? static_cast<unsigned>(bound) : width;
    }

    [[nodiscard]] constexpr unsigned context_band() const noexcept {
        if (last_key == 0U) return 0U;
        if (last_key < kDecodeSplitMinKeys) return 1U;
        if (last_key <= 2048U) return 2U;
        if (last_key <= kDecodeShortMaxKeys) return 3U;
        if (last_key <= kDecodeMediumMaxKeys) return 4U;
        return 5U;
    }

    [[nodiscard]] constexpr unsigned key_bound(unsigned cache_slots, unsigned window) const noexcept {
        const auto band = context_band();
        constexpr unsigned upper[] = {UINT32_MAX, kDecodeSplitMinKeys - 1U, 2048U,
                                      kDecodeShortMaxKeys, kDecodeMediumMaxKeys, UINT32_MAX};
        const auto end = upper[band] < cache_slots ? upper[band] : cache_slots;
        return visible_keys(end, window);
    }

    [[nodiscard]] constexpr unsigned visible_keys(unsigned end, unsigned window) const noexcept {
        // Adjacent queries share the union of their sliding windows.
        const auto union_keys = std::uint64_t{window} + (max_q_len ? max_q_len - 1U : 0U);
        return window != 0U && union_keys < end ? static_cast<unsigned>(union_keys) : end;
    }

    // Only admitted verify shapes can change the graph's launches. Keep their
    // context band in the key without specializing captures on every position.
    [[nodiscard]] constexpr std::uint64_t graph_key() const noexcept {
        if (max_q_len < 2U || max_q_len > max_packed_rows || four_row_tiles > UINT16_MAX) return 0U;
        return (std::uint64_t{num_reqs} << 32U) | (std::uint64_t{four_row_tiles} << 16U) |
               (context_band() << 8U) | max_q_len;
    }
};

enum class DecodePlanReason : unsigned { unavailable, shape, full_wave, width_band, cta_supply, packed, long_context, fixed_grid };

struct DecodePlan {
    unsigned matrix_rows = 0; // zero selects one query position per warp
    unsigned tile_rows = DecodeRequestShape::fallback_rows;
    unsigned tiles = 0;
    unsigned splits = 1;
    unsigned key_block = 32;
    DecodePlanReason reason = DecodePlanReason::unavailable;
    unsigned key_bound = 0U;

    static constexpr unsigned max_splits = 16;
    static constexpr unsigned min_long_splits = 2;
    static constexpr unsigned keys_per_split = 128;

    static constexpr std::size_t workspace_row_pairs(unsigned mixed_rows, unsigned context) {
        constexpr unsigned base_pairs = 256U;
        const auto long_pairs = std::size_t{mixed_rows} * min_long_splits;
        return context > kDecodeShortMaxKeys && long_pairs > base_pairs ? long_pairs : base_pairs;
    }

    STRIX_DECODE_PLAN_HD static constexpr unsigned useful_splits(unsigned visible_keys, unsigned key_block,
                                                                 unsigned capacity) {
        if (visible_keys < kDecodeSplitMinKeys || capacity <= 1U) return 1U;
        const unsigned min_keys = key_block > keys_per_split / 2U ? 2U * key_block : keys_per_split;
        const unsigned bound = visible_keys / min_keys;
        return bound == 0U ? 1U : bound < capacity ? bound : capacity;
    }
};

[[nodiscard]] constexpr DecodePlan plan_decode(DecodeRequestShape shape, unsigned group,
                                                unsigned visible_keys, unsigned kv_heads,
                                                unsigned multiprocessors, unsigned split_capacity = 1,
                                                unsigned requested_key_block = 0,
                                                unsigned max_key_block = 128) {
    DecodePlan fallback{.tiles = shape.four_row_tiles, .reason = DecodePlanReason::shape, .key_bound = visible_keys};
    if (shape.num_reqs == 0U || shape.max_q_len < 2U || shape.max_q_len > DecodeRequestShape::max_packed_rows ||
        group == 0U || group > 16U || kv_heads == 0U)
        return fallback;
    // Keep a GQA group inside one 16-row panel, including for M32.
    const unsigned panel = 16U / group;
    if (shape.max_q_len > 2U * panel) return fallback;

    using exec::CudaDecodeRoute;
    const auto band = exec::cuda_width_band(shape.num_reqs, visible_keys);
    const auto fallback_ctas = std::uint64_t{shape.four_row_tiles} * kv_heads;
    if (band.route != CudaDecodeRoute::long_context && multiprocessors != 0U && fallback_ctas >= multiprocessors) {
        fallback.reason = DecodePlanReason::full_wave;
        return fallback;
    }
    if (band.route == CudaDecodeRoute::incumbent) {
        fallback.reason = DecodePlanReason::width_band;
        return fallback;
    }

    const unsigned preferred = requested_key_block != 0U ? requested_key_block : band.key_block;
    const unsigned key_block = preferred <= max_key_block ? preferred : max_key_block;
    const auto packed_ctas = std::uint64_t{shape.num_reqs} * kv_heads;
    auto target = multiprocessors == 0U ? 1U : 1U + (multiprocessors - 1U) / packed_ctas;
    // At long context, shorten each CTA's serial key scan even for a full grid.
    if (band.route == CudaDecodeRoute::long_context && target < DecodePlan::min_long_splits)
        target = DecodePlan::min_long_splits;
    if (split_capacity > DecodePlan::max_splits) split_capacity = DecodePlan::max_splits;
    if (target < split_capacity) split_capacity = static_cast<unsigned>(target);
    const unsigned splits = DecodePlan::useful_splits(visible_keys, key_block, split_capacity);
    if (packed_ctas * splits < fallback_ctas) {
        fallback.reason = DecodePlanReason::cta_supply;
        return fallback;
    }
    const bool two_panels = shape.max_q_len > panel;
    const auto reason = band.route == CudaDecodeRoute::long_context ? DecodePlanReason::long_context :
                                                                      DecodePlanReason::packed;
    return {two_panels ? 32U : 16U, two_panels ? 2U * panel : panel, shape.num_reqs, splits,
            key_block, reason, visible_keys};
}

// Strided key blocks in the visible union. Bounds stay in logical position
// space for both linear and ring caches.
struct DecodeKeyBlocks {
    unsigned begin;
    unsigned blocks;

    STRIX_DECODE_PLAN_HD static constexpr DecodeKeyBlocks cover(unsigned first, unsigned end, unsigned key_block) {
        const unsigned begin = first / key_block * key_block;
        return {begin, 1U + (end - 1U - begin) / key_block};
    }

    STRIX_DECODE_PLAN_HD constexpr unsigned for_split(unsigned split, unsigned splits) const {
        return split < blocks ? 1U + (blocks - 1U - split) / splits : 0U;
    }
};

// Served FAST arithmetic. Key blocks are addressed in logical positions,
// including for rings. The split rank is absolute_block % splits, and the
// merge visits ranks in ascending order. None of these inputs describes a CTA.
struct DecodeRowSplit {
    static constexpr unsigned key_block = 64U;
    static constexpr unsigned max_splits = DecodePlan::max_splits;
    static constexpr unsigned packed_rows = DecodeRequestShape::max_packed_rows;

    DecodeKeyBlocks keys;
    unsigned splits;

    STRIX_DECODE_PLAN_HD static constexpr unsigned capacity(unsigned visible_keys) {
        if (visible_keys < kDecodeSplitMinKeys) return 1U;
        if (visible_keys < 1024U) return 4U;
        if (visible_keys < 2048U) return 8U;
        return max_splits;
    }

    STRIX_DECODE_PLAN_HD static constexpr DecodeRowSplit at(unsigned position, unsigned window) {
        const unsigned end = position + 1U;
        const unsigned first = window != 0U && window < end ? end - window : 0U;
        return {DecodeKeyBlocks::cover(first, end, key_block), capacity(end - first)};
    }

    STRIX_DECODE_PLAN_HD constexpr unsigned block_offset(unsigned shard) const {
        // The power-of-two bands let both the absolute phase and its inverse
        // use an unsigned mask in the inner launch.
        return (shard - keys.begin / key_block) & (splits - 1U);
    }

    STRIX_DECODE_PLAN_HD constexpr bool shares_key_scan(DecodeRowSplit other) const {
        return keys.begin == other.keys.begin && keys.blocks == other.keys.blocks && splits == other.splits;
    }

    static constexpr std::size_t workspace_floats(unsigned rows, unsigned splits, unsigned heads, unsigned dim) {
        return std::size_t{rows} * splits * heads * (dim + 2U);
    }
};

// Only rows of one request with the same block scan can share a query panel.
// A launch slice can start or end anywhere in that run: the tile affects
// addresses and panel placement only. `continues` is false at row zero.
template <class Continues>
STRIX_DECODE_PLAN_HD constexpr unsigned row_split_tile_rows(unsigned first, unsigned width, bool pack,
                                                            Continues continues) {
    if (!pack) return 1U;
    unsigned head = first;
    while (head != 0U && continues(head)) --head;
    if ((first - head) % DecodeRowSplit::packed_rows != 0U) return 0U;
    unsigned rows = 1U;
    while (rows < DecodeRowSplit::packed_rows && rows < width - first && continues(first + rows)) ++rows;
    return rows;
}

// Compact launch of the row split. The row grid (kv head, row, shard < bound)
// has one CTA per row and shard; only tile heads with shard < splits work, and a
// non-writing row clears its output at shard 0. These work items are enumerated
// here in row order, then shard order, and the CTAs of a fixed grid take items
// y, y + Y, ... Every item runs the same body with the same row, rows, shard and
// record slot as its row-grid CTA, so the output does not depend on Y or on how
// many rows are live. Only rows of the launch slice are read.
//
// One word per row: shards (min(splits, bound)) | writes | continues.
// `continues` is the pairwise join `lanes.continues(row)` and equal key scans of
// row and row - 1; it is false at the slice start. Within a joined run every row
// has the scan of the run start, so a tile head is a run offset multiple of 8.
struct RowSplitWork {
    static constexpr unsigned max_rows = 1024U;
    static constexpr unsigned writes_bit = 1U << 8U;
    static constexpr unsigned continues_bit = 1U << 9U;
    // Shards live in the low 8 bits: launchers refuse a split bound above this (it would alias the flags).
    static constexpr unsigned max_shards = 0xffU;

    STRIX_DECODE_PLAN_HD static constexpr unsigned word(bool writes, bool continues, unsigned splits,
                                                        unsigned bound) {
        const unsigned shards = splits < bound ? splits : bound;
        return (shards & 0xffU) | (writes ? writes_bit : 0U) | (writes && continues ? continues_bit : 0U);
    }
    STRIX_DECODE_PLAN_HD static constexpr bool writes(unsigned word) { return (word & writes_bit) != 0U; }
    STRIX_DECODE_PLAN_HD static constexpr bool continues(unsigned word) { return (word & continues_bit) != 0U; }
    STRIX_DECODE_PLAN_HD static constexpr unsigned shards(unsigned word) { return word & 0xffU; }
    // Items of one row at `offset` rows after its run start (a clear is one item).
    STRIX_DECODE_PLAN_HD static constexpr unsigned items(unsigned word, unsigned offset, bool pack) {
        if (!writes(word)) return 1U;
        if (pack && offset % DecodeRowSplit::packed_rows != 0U) return 0U;
        return shards(word);
    }
    // Rows of the tile headed by y (row_split_tile_rows on the words).
    template <class Words>
    STRIX_DECODE_PLAN_HD static constexpr unsigned tile_rows(const Words& words, unsigned y, unsigned width,
                                                             bool pack) {
        if (!pack) return 1U;
        unsigned rows = 1U;
        while (rows < DecodeRowSplit::packed_rows && rows < width - y && continues(words[y + rows])) ++rows;
        return rows;
    }
    // Row of item k from the inclusive item prefix (prefix[width - 1] > k).
    template <class Prefix>
    STRIX_DECODE_PLAN_HD static constexpr unsigned find(const Prefix& prefix, unsigned width, unsigned k) {
        unsigned lo = 0U, hi = width - 1U;
        while (lo < hi) {
            const unsigned mid = lo + (hi - lo) / 2U;
            if (prefix[mid] > k) hi = mid; else lo = mid + 1U;
        }
        return lo;
    }
    // Rows of one thread's chunk in the device scan.
    STRIX_DECODE_PLAN_HD static constexpr unsigned chunk_rows(unsigned width, unsigned threads) {
        return (width + threads - 1U) / threads;
    }
    // CTAs per KV head: enough for `resident` CTAs per SM, never more than the
    // items of the row grid. A device constant, not arithmetic.
    static constexpr unsigned grid(unsigned rows, unsigned bound, unsigned resident, unsigned multiprocessors,
                                   unsigned kv_heads) {
        const auto most = std::uint64_t{rows} * (bound == 0U ? 1U : bound);
        const unsigned heads = kv_heads == 0U ? 1U : kv_heads;
        const auto fill = (std::uint64_t{multiprocessors} * (resident == 0U ? 1U : resident) + heads - 1U) / heads;
        const auto y = most < fill ? most : fill;
        return y == 0U ? 1U : static_cast<unsigned>(y);
    }
    // Two layouts of the same work (same keys, shard order, partials and merge): the deeper one overlaps the
    // next KV tile with the current tile's math but fits fewer CTAs per SM. The grid fills SMs x resident CTAs,
    // so the deeper layout is taken only while it launches as many CTAs as the shallow one (the grid is still
    // item-bound under its own residency). Once residency bounds the grid it would trade resident warps, which
    // hide the same load latency, for in-CTA overlap: a wide verify round would run on a fraction of the CTAs.
    static constexpr bool deeper_fills(unsigned rows, unsigned bound, unsigned deep_resident, unsigned resident,
                                       unsigned multiprocessors, unsigned kv_heads) {
        return grid(rows, bound, deep_resident, multiprocessors, kv_heads) >=
               grid(rows, bound, resident, multiprocessors, kv_heads);
    }
    // Sequential reference of the device enumeration (host tests): emit(k, row, shard).
    template <class Words, class Emit>
    static constexpr unsigned describe(const Words& words, unsigned width, bool pack, Emit emit) {
        unsigned start = 0U, k = 0U;
        for (unsigned y = 0U; y < width; ++y) {
            if (!continues(words[y])) start = y;
            const unsigned n = items(words[y], y - start, pack);
            for (unsigned j = 0U; j < n; ++j) emit(k++, y, j);
        }
        return k;
    }
};

// The writer traverses the lane columns once. Continues(row) joins two
// writing rows in the same request. The emitted tiles retain lane offsets
// so the consumers can address output rows across padding holes.
template <class Writes, class Continues, class Emit>
constexpr unsigned describe_decode_tiles(unsigned width, unsigned tile_rows, Writes writes, Continues continues,
                                         Emit emit) {
    unsigned tiles = 0;
    for (unsigned first = 0; first < width;) {
        if (!writes(first)) {
            ++first;
            continue;
        }
        unsigned rows = 1;
        while (rows < tile_rows && rows < width - first && continues(first + rows)) ++rows;
        emit(tiles++, DecodeRequestTile{first, rows});
        first += rows;
    }
    return tiles;
}

template <class Emit>
constexpr unsigned describe_prepared_decode_tiles(std::span<const lanes::PreparedBf16Lane> lanes, Emit emit) {
    const auto continues = [&](unsigned i) {
        const auto& a = lanes[i];
        const auto& b = lanes[i - 1U];
        return a.keys == b.keys && a.values == b.values && a.cache_slots == b.cache_slots && a.wrapped == b.wrapped &&
               a.first_position == b.first_position + 1U;
    };
    const auto rows = static_cast<unsigned>(lanes.size());
    return describe_decode_tiles(rows, rows, [](unsigned) { return true; }, continues, emit);
}

[[nodiscard]] constexpr DecodeRequestShape describe_prepared_decode_visit(
    std::span<const lanes::PreparedBf16Lane> lanes) {
    DecodeRequestShape shape{};
    describe_prepared_decode_tiles(lanes, [&](unsigned, DecodeRequestTile tile) {
        shape.add(tile.live_rows, lanes[tile.first_row].first_position);
    });
    return shape;
}

} // namespace strix::attn

#undef STRIX_DECODE_PLAN_HD
