#pragma once

#include "dense_flash_keysplit.hpp"
#include "strix/attn/decode_split_fill.hpp"

#include <climits>

namespace strix::attn_core::dense {

inline constexpr unsigned kMaxCohortDecodeRows = 8U;
inline constexpr unsigned kDecodeKeyTileRows = 16U;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_COHORT_HD __host__ __device__
#else
#define STRIX_COHORT_HD
#endif

// Tile indices are absolute. A query's original split uses its own visible
// interval and the original ceil(tiles / splits) stride.
struct DecodeKeyPartition {
    unsigned begin, end, share, splits;

    STRIX_COHORT_HD constexpr unsigned nonempty_splits() const {
        return 1U + (end - begin - 1U) / share;
    }

    STRIX_COHORT_HD constexpr unsigned split_end(unsigned split) const {
        const unsigned stop = begin + (split + 1U) * share;
        return stop < end ? stop : end;
    }

    STRIX_COHORT_HD constexpr bool permits_cut(unsigned tile) const {
        return tile <= begin || tile >= end || (tile - begin) % share == 0U;
    }
};

static_assert(::strix::attn::split_fill::kMaxSplits == kKeySplitMaxChunks &&
              ::strix::attn::split_fill::kKeyTileRows == kDecodeKeyTileRows);

// `fill` 0 is the incumbent rule (one split per 128 keys). A nonzero fill is the launch count of the batch planner
// (strix/attn/decode_split_fill.hpp, FAST/TURBO): the same tile range in min(fill, tiles, 16) shares.
STRIX_COHORT_HD inline DecodeKeyPartition decode_key_partition(unsigned position, unsigned window,
                                                               unsigned fill = 0U) {
    const unsigned begin = mask::window_lo(position, window) / kDecodeKeyTileRows;
    const unsigned end = position / kDecodeKeyTileRows + 1U;
    const unsigned splits = fill == 0U ? small_row_key_splits(position, 1U, window)
                                       : ::strix::attn::split_fill::position_splits(end - begin, fill);
    return {begin, end, (end - begin + splits - 1U) / splits, splits};
}

struct CohortDecodeTiles {
    // For consecutive causal queries, the earliest query starts at the
    // earliest tile. Its split ends are the only candidate internal cuts.
    unsigned cuts[kKeySplitMaxChunks + 2U]{};
    unsigned bands{};
};

inline CohortDecodeTiles cohort_decode_tiles(unsigned first, unsigned rows, unsigned window) {
    CohortDecodeTiles plan{};
    if (rows == 0U || rows > kMaxCohortDecodeRows || first > UINT_MAX - kDecodeKeyTileRows ||
        rows > UINT_MAX - kDecodeKeyTileRows - first) return plan;
    DecodeKeyPartition partitions[kMaxCohortDecodeRows];
    for (unsigned row = 0; row < rows; ++row)
        partitions[row] = decode_key_partition(first + row, window);

    const auto lead = partitions[0];
    const unsigned end = partitions[rows - 1U].end;
    plan.cuts[0] = lead.begin;
    for (unsigned split = 0; split < lead.nonempty_splits(); ++split) {
        const unsigned cut = lead.split_end(split);
        if (cut >= end) break;
        bool leaves_splits_whole = true;
        for (unsigned row = 1; row < rows; ++row)
            leaves_splits_whole &= partitions[row].permits_cut(cut);
        if (leaves_splits_whole) plan.cuts[++plan.bands] = cut;
    }
    plan.cuts[++plan.bands] = end;
    return plan;
}

#undef STRIX_COHORT_HD

}  // namespace strix::attn_core::dense
