#pragma once

// Backend-neutral geometry of a wide multi-stream hyper-connection (HC) projection / output pair: every constant
// the tile kernels derive from the model's hidden size, stream count and low rank. The values come from the model
// description (strix/model/bind.hpp binds them from models/<model>.toml); no model number is written here.
//
//   width       Streams * Hidden: the flattened stream width the projection reduces over;
//   stages      width / 32: staged steps of 32 K values;
//   stage_pitch halves per staged LDS row of 32 K values (the 80-byte row that keeps the 16-byte loads conflict-free);
//   rank_blocks Rank / 32: Q8_0 blocks of one up-weight row;
//   width_blocks width / 32: Q8_0 blocks of one width-long (down / projection) weight row;
//   stream_stages Hidden / 32: staged steps of one stream (stage / stream_stages is the stream of a stage);
//   down / up   FP16 pack sizes (halves) of the projection (Rank x width) and output (Streams x Hidden x Rank) weights.

#include <cstdint>

namespace strix::core::hc {

template <unsigned Hidden, unsigned Streams, unsigned Rank>
struct WideGeometry {
    static constexpr unsigned hidden = Hidden;
    static constexpr unsigned streams = Streams;
    static constexpr unsigned rank = Rank;
    static constexpr unsigned k_step = 32U;
    static constexpr unsigned width = Streams * Hidden;
    static constexpr unsigned stages = width / k_step;
    static constexpr unsigned stage_pitch = k_step + 8U;
    static constexpr unsigned rank_blocks = Rank / k_step;
    static constexpr unsigned width_blocks = width / k_step;
    static constexpr unsigned stream_stages = Hidden / k_step;
    static constexpr std::uint64_t down_pack_halves = std::uint64_t{Rank} * width;
    static constexpr std::uint64_t up_pack_halves = std::uint64_t{Streams} * Hidden * Rank;
    static_assert(Hidden != 0U && Streams != 0U && Rank != 0U);
    static_assert(width % k_step == 0U && Rank % k_step == 0U, "the staged K step divides the width and the rank");
    static_assert(Hidden % k_step == 0U, "a staged K step never straddles two streams");
    static_assert(std::uint64_t{Streams} * Hidden <= 0xffffffffU, "the flattened width fits 32 bits");
};

// Split-K tile policy over a wide geometry: the projection reduces one width-long row with Tiles waves, wave w
// owning the disjoint feature tile [w * tile, (w + 1) * tile) and loading it as `parts` steps of `part` features
// (Lanes lanes x Vector consecutive features). Tile count, lanes and vector width are backend policy; the tile
// extent and the part count follow from the model geometry.
//   tile             width / Tiles features per wave;
//   parts            tile / part steps per wave;
//   tile_blocks      Q8_0 blocks of one tile (a tile starts on a block boundary);
//   part_blocks      Q8_0 blocks of one part;
//   tiles_per_stream Tiles / Streams: tile t belongs to stream t / tiles_per_stream (per-stream RMS inverses).
template <class Geometry, unsigned Tiles = 16U, unsigned Lanes = 32U, unsigned Vector = 4U>
struct SplitTiles {
    using geometry = Geometry;
    static constexpr unsigned tiles = Tiles;
    static constexpr unsigned lanes = Lanes;
    static constexpr unsigned vector = Vector;
    static constexpr unsigned part = Lanes * Vector;
    static constexpr unsigned tile = Geometry::width / Tiles;
    static constexpr unsigned parts = tile / part;
    static constexpr unsigned tile_blocks = tile / Geometry::k_step;
    static constexpr unsigned part_blocks = part / Geometry::k_step;
    static constexpr unsigned tiles_per_stream = Tiles / Geometry::streams;
    static_assert(Tiles != 0U && Lanes != 0U && Vector != 0U);
    static_assert(Geometry::width % (Tiles * part) == 0U, "every tile is a whole number of parts");
    static_assert(part % Geometry::k_step == 0U, "a part is a whole number of Q8_0 blocks");
    static_assert(Tiles % Geometry::streams == 0U && tiles_per_stream * tile == Geometry::hidden,
                  "a tile never straddles two streams");
};

// Compile-time list of the wide geometries a backend instantiates. A runtime (hidden, streams, rank) triple selects
// the matching compiled trait (index), or none (index == size): callers then decline to their generic route.
template <class... Geometries>
struct GeometryList {
    static constexpr unsigned size = sizeof...(Geometries);
};

template <class Geometry>
constexpr bool matches(std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank) noexcept {
    return hidden == Geometry::hidden && streams == Geometry::streams && rank == Geometry::rank;
}

template <class... Geometries>
constexpr unsigned find_geometry(GeometryList<Geometries...>, std::uint64_t hidden, std::uint64_t streams,
                                 std::uint64_t rank) noexcept {
    unsigned index = 0U, found = sizeof...(Geometries);
    ((found == sizeof...(Geometries) && matches<Geometries>(hidden, streams, rank) ? (found = index, ++index)
                                                                                   : ++index), ...);
    return found;
}

// Calls fn.template operator()<G>() with the compiled geometry G matching the runtime triple; false when none does.
template <class... Geometries, class Fn>
bool with_geometry(GeometryList<Geometries...>, std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank,
                   Fn&& fn) {
    return ((matches<Geometries>(hidden, streams, rank) ? (fn.template operator()<Geometries>(), true) : false) || ...);
}

// Same selection by the flattened width alone (bodies whose arithmetic depends on the width only).
template <class... Geometries>
constexpr bool has_width(GeometryList<Geometries...>, std::uint64_t width) noexcept {
    return ((width == Geometries::width) || ...);
}

template <class... Geometries, class Fn>
bool with_width(GeometryList<Geometries...>, std::uint64_t width, Fn&& fn) {
    return ((width == Geometries::width ? (fn.template operator()<Geometries>(), true) : false) || ...);
}

// Byte geometry of a lane-chain weight tile (core/hc_lane_chain.hpp): one lane per weight row of Rank codes stored
// as Rank / 32 blocks; a wave stages 32 consecutive rows. Q8_0 blocks are 34 bytes (FP16 scale, 32 codes); the
// Q6P32 copy stores the same codes and scales in 26 bytes per block.
template <bool Q6P32>
struct LaneChainTile {
    static constexpr std::uint64_t block_bytes = Q6P32 ? 26U : 34U;
    static constexpr std::uint32_t codes_per_block = 32U;
    // Bytes of one weight row: (Rank / 32) blocks (the block count is formed in 32 bits, as the launchers form it).
    static constexpr std::uint64_t row_bytes(std::uint32_t rank) noexcept {
        return static_cast<std::uint64_t>(rank / codes_per_block) * block_bytes;
    }
    // Bytes of one staged wave tile of 32 rows: block_bytes * Rank (a multiple of 16 bytes when Rank % 32 == 0).
    static constexpr std::uint64_t tile_bytes(std::uint32_t rank) noexcept { return block_bytes * rank; }
};

// CTA organisation of the one-row lane-chain HC output: Features output features per stream per CTA and
// 32 / Features streams per wave, one lane per (stream, feature) output. Lane L of wave W owns stream
// W * (32 / Features) + L / Features and feature L % Features; its weight row is row L of the wave's 32-row tile
// (the streams' Features-row slices are staged back to back), so every output keeps its own chain, gate and mix order.
// Features 32 is the incumbent form (one stream per wave, 34 * rank + 128 LDS bytes per stream at Q8_0); Features 16
// halves the LDS per CTA and doubles the CTA count (Qwen4 rank 256, 4 streams: 17,664 instead of 35,328 bytes, so
// all 128 CTAs of a row are resident in one round on a 128 KiB-per-WGP part instead of 64 CTAs in two rounds).
template <std::uint32_t Features>
struct LaneChainOutputCta {
    static_assert(Features == 32U || Features == 16U || Features == 8U);
    static constexpr std::uint32_t features = Features;
    static constexpr std::uint32_t streams_per_wave = 32U / Features;
    static constexpr bool admits(std::uint64_t hidden, std::uint64_t streams) noexcept {
        return streams != 0U && streams % streams_per_wave == 0U && hidden % Features == 0U;
    }
    static constexpr std::uint32_t waves(std::uint32_t streams) noexcept { return streams / streams_per_wave; }
    static constexpr std::uint32_t stream(std::uint32_t wave, std::uint32_t lane) noexcept {
        return wave * streams_per_wave + lane / Features;
    }
    static constexpr std::uint32_t feature(std::uint32_t lane) noexcept { return lane % Features; }
    // Bytes of one stream's staged slice (Features rows); a multiple of 16 when rank % 32 == 0.
    template <bool Q6P32>
    static constexpr std::uint64_t stream_bytes(std::uint32_t rank) noexcept {
        return LaneChainTile<Q6P32>::row_bytes(rank) * Features;
    }
    // LDS of one CTA (Q8_0 sizing also covers the smaller Q6P32 tiles): the staged rows plus one FP32 gate per output.
    static constexpr std::uint64_t lds_bytes(std::uint64_t streams, std::uint32_t rank) noexcept {
        return streams * (stream_bytes<false>(rank) + 4U * Features);
    }
};

// Cooperative staging of the one-row Q8_0 lane chain (LaneX form): a wave of Lanes lanes owns Chains weight rows and
// walks them one 256-feature group at a time (8 Q8_0 blocks = 272 bytes = 17 words of 16 bytes per row). The group
// of all Chains rows is Chains * 17 words; lane L loads words w = L + Lanes * j (j < words_per_lane), word w being
// word w % 17 of row w / 17, and stores it at LDS word w; chain c reads its row back from words c * 17 .. c * 17 + 16.
// Only where the bytes travel changes: each chain sees the bytes of its own row in the same order.
template <std::uint32_t Chains, std::uint32_t Lanes>
struct LaneChainRing {
    static constexpr std::uint32_t group_features = 256U;
    static constexpr std::uint64_t group_bytes = (group_features / 32U) * 34U;
    static constexpr std::uint32_t words_per_row = static_cast<std::uint32_t>(group_bytes / 16U);
    static constexpr std::uint32_t group_words = Chains * words_per_row;
    static constexpr std::uint32_t words_per_lane = (group_words + Lanes - 1U) / Lanes;
    static_assert(group_bytes % 16U == 0U && Chains <= Lanes);
    static constexpr std::uint32_t word(std::uint32_t lane, std::uint32_t j) noexcept { return lane + Lanes * j; }
    static constexpr std::uint32_t row_of(std::uint32_t w) noexcept { return w / words_per_row; }
    // Byte offset of word w of group g inside its weight row.
    static constexpr std::uint64_t row_offset(std::uint32_t g, std::uint32_t w) noexcept {
        return static_cast<std::uint64_t>(g) * group_bytes + static_cast<std::uint64_t>(w % words_per_row) * 16U;
    }
    static constexpr std::uint32_t lds_word(std::uint32_t chain, std::uint32_t v) noexcept {
        return chain * words_per_row + v;
    }
    // Ring schedule: group g is staged in slot g % depth; its weight words are issued depth groups ahead (in slot
    // g % depth, right after the slot stored group g - depth to LDS), its features right after the chain of group
    // g - depth (one slot of lead). The device loop unrolls the depth slots, so its body is depth x 256 chain elements:
    // depth 2 keeps it at ~17 KB (gfx1151 ISA), under the 32 KB WGP instruction cache; depth 4 (34 KB) thrashed it.
    static constexpr std::uint32_t depth = 2U;
    static constexpr std::uint32_t slot(std::uint32_t group) noexcept { return group % depth; }
    // Whole ring turns only (no tail); issues past the last group reload the last group (in bounds, never consumed).
    static constexpr bool admits(std::uint64_t width) noexcept { return width % (static_cast<std::uint64_t>(group_features) * depth) == 0U; }
};

// Loads-ahead geometry of the HC norm (prepare_hyper_norm_kernel / rows_prepare_hyper_norm_kernel, Threads threads per
// stream): when hidden <= Count * Threads a thread loads its features lane + k * Threads (k < Count) and their norm
// weights before the first FMA and keeps them for the product pass. Ascending k is the feature loop's order (lane,
// lane + Threads, ...), so the sum of squares has the loop's leaves.
template <std::uint32_t Count, std::uint32_t Threads>
struct NormAhead {
    static constexpr std::uint32_t count = Count;
    static constexpr bool admits(std::uint32_t hidden) noexcept { return hidden <= Count * Threads; }
    static constexpr std::uint32_t feature(std::uint32_t lane, std::uint32_t k) noexcept { return lane + k * Threads; }
};

// Inputs ahead of the one-row lane-chain HC output (lane_chain_hyper_output_kernel): lane L holds low[32 b + L] for
// b < Regs (rank <= 32 Regs, rank % 32 == 0); the chain reads input k of block b as readlane(register b, k), which is
// low[32 b + k], the index the incumbent read.
template <std::uint32_t Regs>
struct OutputLowRegs {
    static constexpr std::uint32_t regs = Regs;
    static constexpr bool admits(std::uint32_t rank) noexcept { return rank <= 32U * Regs && rank % 32U == 0U; }
    static constexpr std::uint32_t loaded(std::uint32_t lane, std::uint32_t b) noexcept { return 32U * b + lane; }
};

// Work grouping of the multi-row HC launch (launch_hyper_rows). Both choices regroup independent chains only, so
// neither changes a bit; they set how many waves share one staged weight image and how often activations are reread.
//
// Row-split output: a cohort piece of kRowSplitRows rows runs the row-split lane-chain output (G groups of `streams`
// waves share one staged up tile, Count / G row chains per lane, every chain in its block / code order) instead of
// the one-accumulator form whose lane walks all rows serially. It is admitted with and without the split-K
// projection: both projections leave the same FP32 low table that the output chains read. row_split = false keeps
// the one-accumulator form for a split-K piece (rollback / A/B).
inline constexpr std::uint32_t kRowSplitRows = 16U;
constexpr bool cohort_row_split_output(std::uint32_t count, bool splitk_projection, bool row_split) noexcept {
    return count == kRowSplitRows && (!splitk_projection || row_split);
}

// Split-K projection outputs per block. Every block reads its outputs' weight rows once and the whole normalized
// row of every input row, so the activation rereads scale with blocks x rows; output chains (lane tree, ordered
// tile sum) do not depend on how many outputs share a block. From kWideSplitkRows rows on, 4 outputs per block halve
// the rereads and the activation loads at equal FMA work (the 2-output grid also needs a second residency round
// there); below it 2 stay the default (measured best at up to 8 rows). forced: an explicit value was given; value 1,
// 2, 4 or 8 is used as is, any other explicit value selects 2, as before. wide = false keeps 2 at every row count.
inline constexpr std::uint32_t kWideSplitkRows = 16U;
constexpr std::uint32_t splitk_outputs_per_block(std::uint32_t count, bool forced, long value, bool wide) noexcept {
    if (forced) return value == 1 || value == 2 || value == 4 || value == 8 ? static_cast<std::uint32_t>(value) : 2U;
    return wide && count >= kWideSplitkRows ? 4U : 2U;
}

// WMMA cohort step (the backend lever, opt-in): a decode cohort round of kCohortWmmaMinRows rows or more runs the
// prompt-time WMMA projection and WMMA output over one uniform-pitch staging image of all its rows, instead of the
// split-K / lane-chain forms per 8..32-row piece. The norm keeps its rows kernel (same normalized bits); the low
// values, the injection and the output take the WMMA arithmetic, so the step changes bits and belongs to the tiers
// that admit the WMMA prompt forms (fast_wmma: never EXACT). Below the bound a 16-row WMMA tile is mostly padding
// and the incumbent forms stay. Every other condition is a fail-closed capability of the backend at the call:
//   wmma_geometry    the HC shape has a compiled WMMA trait;
//   wmma_output      the resolved output form is a WMMA output (the FP32 lane-chain output keeps the incumbent);
//   q8_weights       Q8_0 down / up weights of the geometry at the alignment the WMMA forms read;
//   diagnostic_forms a check mode or an alternative storage form of the WMMA route is selected;
//   captured         the launch is recorded for replay (the staging image is the cohort owner's, not per recording);
//   scratch_ready    the cohort owner reserved its own WMMA workspace at setup, ordered on the launch stream
//                    (HipHcCohortWmmaWorkspace; never the prefill scratch, and execution never allocates).
inline constexpr std::uint32_t kCohortWmmaMinRows = 12U;
struct CohortWmmaQuery {
    std::uint32_t rows = 0;
    std::uint32_t max_rows = 0;  // cohort operator rows, bounded by the WMMA low-image rows
    bool requested = false;      // the lever
    bool ab_off = false;         // in-process A/B cycle with the feature listed
    bool fast_wmma = false;
    bool wmma_geometry = false;
    bool wmma_output = false;
    bool q8_weights = false;
    bool diagnostic_forms = false;
    bool captured = false;
    bool scratch_ready = false;
};
constexpr bool cohort_wmma_rows(std::uint32_t rows, std::uint32_t max_rows) noexcept {
    return rows >= kCohortWmmaMinRows && rows <= max_rows;
}
constexpr bool cohort_wmma_admitted(const CohortWmmaQuery& q) noexcept {
    return q.requested && !q.ab_off && q.fast_wmma && cohort_wmma_rows(q.rows, q.max_rows) && q.wmma_geometry &&
        q.wmma_output && q.q8_weights && !q.diagnostic_forms && !q.captured && q.scratch_ready;
}

}  // namespace strix::core::hc
