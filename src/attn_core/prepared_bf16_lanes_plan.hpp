#pragma once

// Decode lanes of a multi-request step for the prepared BF16 flash (prepared_bf16_attention.hpp,
// append_prepared_bf16_lanes). Backend-neutral planning: no device headers.
//
// A lane is one query row of its own sequence: its own K/V cache, its own absolute position. The packed
// images (queries, keys, values, outputs, relative logits, sinks) hold lane l at row l. One launch set (store, flash,
// combine) serves up to kMaxPreparedBf16Lanes lanes; each work-group binds its lane and runs the single-row body.
//
// Batch invariance (EXACT): a lane's split count is the single-row rule of its OWN position
// (small_row_key_splits(position, 1, window)), its key-tile partition is that split's share, its partials live at the
// same offsets relative to its own workspace base, and the merge is the ascending combine. None of these depends on
// the number of lanes or on another lane, so a lane's bits equal the one-lane append_prepared_bf16 bits.

#include "cohort_decode_tiles.hpp"
#include "dense_flash_keysplit.hpp"
#include "strix/attn/prepared_lanes.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::attn_core::dense {

using ::strix::attn::lanes::PreparedBf16Lane;
using ::strix::attn::lanes::kMaxPreparedBf16Lanes;
using ::strix::attn::lanes::distinct_lane_caches;

// Workspace floats one lane owns: one row's partials and statistics at the largest split count.
constexpr std::size_t lane_workspace_floats(unsigned heads, unsigned dim) {
    return workspace_floats(1U, heads, dim, kKeySplitMaxChunks);
}

// Lanes one launch can serve from a Split-K workspace of `workspace` floats (0: the workspace holds no lane).
constexpr unsigned lanes_per_launch(std::size_t workspace, unsigned heads, unsigned dim) {
    const std::size_t per = lane_workspace_floats(heads, dim);
    if (per == 0U) return 0U;
    const std::size_t fit = workspace / per;
    return fit < kMaxPreparedBf16Lanes ? static_cast<unsigned>(fit) : kMaxPreparedBf16Lanes;
}

// Device-descriptor step lanes (append_prepared_bf16_step_lanes) carry no inline lane array, so the 16-lane cap
// above binds only the host-table routes. When the step runs the packed WMMA kernel, one launch serves every lane
// whose private Split-K region fits: a C8 depth-7 round (64 rows) is one store, one flash and one combine per visit
// instead of four serial 16-lane sets of about 100 active work-groups each. Every row still takes its own
// decode_key_partition(position) on the device and its own workspace region, and a launch wider than the 16-lane
// set keeps that set's query tiles (step_lane_tile_period), so the launch size changes only the launch count.
inline constexpr unsigned kStepLaneLaunchRows = 64U;

// Row mode (independent rows, one-row tiles) keeps its incumbent plan: every row when it does not split, otherwise
// the lanes whose regions fit in the incumbent 16-lane workspace (a wider workspace does not widen it).
constexpr unsigned step_row_lanes_per_launch(unsigned count, unsigned splits, std::size_t workspace, unsigned heads,
                                             unsigned dim) {
    if (splits <= 1U) return count;
    const unsigned fit = lanes_per_launch(workspace, heads, dim);
    return fit < count ? fit : count;
}

// Tile period of a step launch of `per_launch` lanes: a launch wider than kMaxPreparedBf16Lanes starts a WMMA query
// tile at every multiple of kMaxPreparedBf16Lanes, exactly where the incumbent's 16-lane sets started one (a window
// that straddled a set boundary keeps its two tiles), so every row keeps its bits. 0 = launch boundaries only.
constexpr unsigned step_lane_tile_period(unsigned per_launch) {
    return per_launch > kMaxPreparedBf16Lanes ? kMaxPreparedBf16Lanes : 0U;
}

// Split-K floats of a decoder that runs step lanes: the incumbent min(rows, 16)-row workspace, or one lane region per
// row up to kStepLaneLaunchRows rows (64 x 16 chunks x heads x (dim + 2) floats: 12.8 MB at 24 heads x 128).
constexpr std::size_t step_lane_workspace_floats(unsigned max_rows, unsigned heads, unsigned dim) {
    const std::size_t incumbent = key_split_workspace_floats(max_rows, heads, dim);
    const std::size_t regions = std::size_t{max_rows < kStepLaneLaunchRows ? max_rows : kStepLaneLaunchRows} *
                                lane_workspace_floats(heads, dim);
    return regions > incumbent ? regions : incumbent;
}

// Lanes per launch of a device-descriptor step; `packed_wmma`: the step runs the packed WMMA kernel. One split needs
// no workspace, otherwise the lanes whose regions fit. Without WMMA the incumbent 16-lane sets stay.
constexpr unsigned step_lanes_per_launch(unsigned count, unsigned splits, std::size_t workspace, unsigned heads,
                                         unsigned dim, bool packed_wmma) {
    if (!packed_wmma) return splits > 1U ? lanes_per_launch(workspace, heads, dim) : kMaxPreparedBf16Lanes;
    if (splits <= 1U) return count;
    const std::size_t per = lane_workspace_floats(heads, dim);
    const std::size_t fit = per == 0U ? 0U : workspace / per;
    if (fit >= count) return count;
    // A launch that leaves lanes for the next one ends on a 16-lane set boundary (step_lane_tile_period).
    const auto lanes = static_cast<unsigned>(fit);
    return lanes > kMaxPreparedBf16Lanes ? lanes - lanes % kMaxPreparedBf16Lanes : lanes;
}

// Lanes of the step launch that starts at `begin`. A trailing lone lane of a 16-lane set (total % 16 == 1) was a
// one-row set of its own whose route can differ (HipDecodeWmma::for_window(1, ...) leaves WMMA for short spans):
// with `split_singleton_set` the wide launch leaves that lane to a launch of its own, as before.
constexpr unsigned step_lane_launch_count(unsigned total, unsigned begin, unsigned per_launch, bool split_singleton_set) {
    unsigned n = per_launch < total - begin ? per_launch : total - begin;
    if (split_singleton_set && per_launch > kMaxPreparedBf16Lanes && n > 1U && begin + n == total &&
        n % kMaxPreparedBf16Lanes == 1U)
        --n;
    return n;
}

// The fixed identity (attention-partition-fixed/v2) owns the generated-row partition: a row's split count must not
// depend on the cohort width, so the batch split planner (STRIX_HIP_DECODE_SPLIT_FILL) never binds under it.
inline unsigned lane_split_fill_bound(unsigned fill, unsigned fixed_chunk_keys = fixed_identity_chunk_keys()) noexcept {
    return fixed_chunk_keys != 0U ? 0U : fill;
}

// The split count of a lane: the single-row rule of its own position, never of the cohort width. A nonzero `fill`
// (FAST/TURBO STRIX_HIP_DECODE_SPLIT_FILL) is the batch planner's launch count capped by the lane's own tiles
// (decode_key_partition); 0 keeps the incumbent rule.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline unsigned lane_key_splits(unsigned position, unsigned window, unsigned fill = 0U) {
    if (fill == 0U) return small_row_key_splits(position, 1U, window);
    return decode_key_partition(position, window, fill).splits;
}

// Split count of a captured one-row step flash (PreparedBf16StepPolicy) under the TURBO step splits
// (attn.hip.decode-step-splits@1): `fill` is the captured split count, the live row takes min(fill, its 16-key tiles,
// 16) splits of the flash's ceil(tiles / splits) share. fill 0 (or more than one row) keeps small_row_key_splits.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline unsigned step_key_splits(unsigned position, unsigned rows, unsigned window, unsigned fill) {
    if (fill == 0U || rows != 1U) return small_row_key_splits(position, rows, window);
    const unsigned tiles = (position >> 4U) - (mask::window_lo(position, window) >> 4U) + 1U;
    return ::strix::attn::split_fill::position_splits(tiles, fill);
}

// Grid depth of a sequence window of `rows` consecutive positions under the batch split planner (0 = incumbent).
inline unsigned sequence_lane_key_splits(unsigned first_position, unsigned rows, unsigned window, unsigned fill) {
    unsigned splits = 1U;
    for (unsigned row = 0U; row < rows; ++row) {
        const unsigned s = lane_key_splits(first_position + row, window, fill);
        splits = s > splits ? s : splits;
    }
    return splits;
}

// Grid depth of a captured device-position step (graph replay) under the batch split planner: the fill itself, a
// capture-time constant (requests, KV heads, CUs). Each replayed row reads its live position and takes
// lane_key_splits(position, window, fill) <= fill, the eager plan of that position; blocks above it exit.
inline unsigned replay_lane_key_splits(unsigned fill) { return fill == 0U ? 1U : fill; }

// Grid depth of one launch: the largest lane split count (lanes above their own count exit).
inline unsigned max_lane_key_splits(std::span<const PreparedBf16Lane> lanes, unsigned window, unsigned fill = 0U) {
    unsigned splits = 1U;
    for (const auto& lane : lanes) {
        const unsigned s = lane_key_splits(lane.first_position, window, fill);
        splits = s > splits ? s : splits;
    }
    return splits;
}

// Lanes of one sequence on one cache (verify windows): the one backend-neutral rule of the lane contract
// (strix/attn/prepared_lanes.hpp sequence_lane_caches), which the CUDA lanes admission binds as well.
inline bool sequence_lane_caches(std::span<const PreparedBf16Lane> lanes, unsigned window) {
    return ::strix::attn::lanes::sequence_lane_caches<PreparedBf16Lane>(lanes, window);
}

// Lane `index` of the packed images in a one-lane argument block (PreparedBf16Args or a struct with its fields):
// query/output rows at index x heads x dim, relative logits at index x heads x extent, sinks at index x heads.
template <class Args>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline Args prepared_bf16_lane_args(const Args& base, const PreparedBf16Lane& lane, unsigned index, unsigned heads,
                                    unsigned dim) {
    Args a = base;
    const std::size_t row = std::size_t(index) * heads * dim;
    a.queries = base.queries + row;
    a.output = base.output + row;
    a.keys = lane.keys;
    a.values = lane.values;
    a.rows = 1U;
    a.first_position = lane.first_position;
    a.cache_slots = lane.cache_slots;
    a.wrapped = lane.wrapped != 0U;
    if (base.relative_bias.logits)
        a.relative_bias.logits = base.relative_bias.logits +
                                 std::size_t(index) * base.relative_bias.heads * base.relative_bias.extent;
    if (base.sinks.logits) a.sinks.logits = base.sinks.logits + std::size_t(index) * base.sinks.heads;
    return a;
}

}  // namespace strix::attn_core::dense
