#pragma once

#include "masks.hpp"
#include "strix/attention_split_plan.hpp"

#include <algorithm>
#include <cstddef>

namespace strix::attn_core::dense {

inline constexpr unsigned kKeySplitMaxRows = 16U;
inline constexpr unsigned kKeySplitTargetKeys = 128U;
inline constexpr unsigned kKeySplitMaxChunks = 16U;

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::size_t workspace_floats(unsigned rows, unsigned heads, unsigned dim, unsigned splits) {
    return splits > 1U ? std::size_t(splits) * rows * heads * (dim + 2U) : 0U;
}

constexpr std::size_t key_split_workspace_floats(unsigned max_rows, unsigned heads, unsigned dim) {
    return workspace_floats(std::min(max_rows, kKeySplitMaxRows), heads, dim, kKeySplitMaxChunks);
}

// For valid consecutive query positions, use the visible union across the rows.
// Dense flash distributes its 16-key tiles of that union across these chunks.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline unsigned small_row_key_splits(unsigned first_position, unsigned rows, unsigned window,
                                     unsigned fixed_chunk = 0U) {
    if (rows == 0U || rows > kKeySplitMaxRows) return 1U;
    // Fixed identity (attention-partition-fixed/v2): every generated row runs alone in its lane with the split count of
    // its OWN position (the one-row rule below); a call needs the grid of its deepest row, the last one.
    const unsigned first = fixed_chunk != 0U ? first_position + rows - 1U : first_position;
    const unsigned keys = fixed_chunk != 0U ? first - mask::window_lo(first, window) + 1U
                                            : first_position - mask::window_lo(first_position, window) + rows;
    const unsigned splits = 1U + (keys - 1U) / kKeySplitTargetKeys;
    return splits < kKeySplitMaxChunks ? splits : kKeySplitMaxChunks;
}

// Noncausal rows share their block suffix. The union begins at row
// zero's window edge, so a long absolute prefix adds no split work.
inline constexpr attn_split::SplitShape kBlockKeySplitShape{kKeySplitTargetKeys, kKeySplitMaxChunks, true};

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr auto block_key_split_plan(unsigned anchor, unsigned rows, unsigned window, bool row_window) {
    if (rows == 0U || rows > kKeySplitMaxRows || window == 0U || rows > ~0U - anchor)
        return attn_split::DecodeSplitPlan{};
    const auto keys = row_window ? mask::block_row_range(anchor, rows, 0U, window)
                                 : mask::block_range(anchor, rows, window);
    return attn_split::decode_split_interval(keys.begin, keys.end - 1U, kBlockKeySplitShape);
}

// The fixed identity (attention-partition-fixed/v2; 0 = incumbent partitions). Configuration only: the serve device
// sets it once at startup when the fixed identity is on (receipt attention_partition=fixed), the prepared binders stamp
// it into PreparedBf16Args::fixed_chunk_keys. Under it every generated row takes the per-row decode partition
// (decode_key_partition: own position and window only, ceil(keys / 128) splits up to 16, ascending merge) in the
// lane kernels (packed_decode::flash / flash_lanes) whatever its verify height, block anchor or cohort width; the
// value is the partition's target chunk (kKeySplitTargetKeys).
inline unsigned& fixed_identity_chunk_keys_slot() noexcept {
    static unsigned keys = 0U;
    return keys;
}
inline unsigned fixed_identity_chunk_keys() noexcept { return fixed_identity_chunk_keys_slot(); }
inline unsigned configure_fixed_identity_partition() noexcept {
    fixed_identity_chunk_keys_slot() = kKeySplitTargetKeys;
    return kKeySplitTargetKeys;
}

constexpr unsigned block_key_split_capacity(unsigned rows, unsigned window) {
    if (rows == 0U || rows > kKeySplitMaxRows || window == 0U || rows > ~0U - window) return 0U;
    return attn_split::decode_split_capacity(window + rows, window + rows, kBlockKeySplitShape);
}

// Segment records are laid out in ascending key order: [max, sum, PV...]
// for every query. This numerical route is distinct from unsplit flash.
struct BlockSplitRecords {
    const float* first;
    std::size_t pitch;
    unsigned splits;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    const float* segment(unsigned index) const { return first + index * pitch; }
};

template <class Math, bool WithSink = false>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
float merge_block_split_component(BlockSplitRecords records, unsigned component,
                                  float sink_score = mask::excluded_score) {
    float max_score = WithSink ? sink_score : mask::excluded_score;
    for (unsigned i = 0; i < records.splits; ++i) {
        const float* record = records.segment(i);
        if (record[1] != 0.0F && record[0] > max_score) max_score = record[0];
    }
    float numerator = 0.0F, denominator = 0.0F;
    if constexpr (WithSink) {
        if (sink_score != mask::excluded_score) denominator = Math::exp2(sink_score - max_score);
    }
    for (unsigned i = 0; i < records.splits; ++i) {
        const float* record = records.segment(i);
        if (record[1] == 0.0F) continue;
        const float weight = Math::exp2(record[0] - max_score);
        denominator = Math::fma(weight, record[1], denominator);
        numerator = Math::fma(weight, record[2U + component], numerator);
    }
    return numerator / denominator;
}

}  // namespace strix::attn_core::dense
