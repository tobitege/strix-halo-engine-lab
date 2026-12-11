#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SELECTED_SPLIT_HD __host__ __device__
#else
#define STRIX_SELECTED_SPLIT_HD
#endif

namespace strix::attn_core::eager_selected {

struct SplitK {
    static constexpr unsigned lanes = 32U;
    static constexpr unsigned threads = 256U;
    static constexpr unsigned slots_per_wave = 4U;
    static constexpr unsigned tile = threads / lanes * slots_per_wave;
    static constexpr unsigned max_splits = 8U;

    static constexpr unsigned count(unsigned selected) {
        const auto tiles = selected / tile + (selected % tile != 0U);
        return tiles < max_splits ? tiles : max_splits;
    }

    static constexpr bool fits(unsigned selected, unsigned capacity, unsigned dim) {
        return selected != 0U && selected <= capacity && dim != 0U && dim <= threads && dim % lanes == 0U &&
            count(selected) * dim <= capacity;
    }

    // Balance consecutive ranges, with at least one selected slot in each launched split.
    STRIX_SELECTED_SPLIT_HD static constexpr unsigned boundary(unsigned selected, unsigned splits, unsigned split) {
        const auto extra = selected % splits;
        return split * (selected / splits) + (split < extra ? split : extra);
    }
};

// Head-grouped split-K (FAST/TURBO, identity qsa-decode-split-k-v2): one workgroup per (row, kv_head, split) whose
// G = attention_heads / kv_heads waves are the query heads of that KV head, so each selected K and V row is loaded
// once per (row, kv_head) from a tile staged in LDS. The split count is chosen per launch, not per row: every row of
// a window shares it, so a token's bits depend on (rows, kv_heads, selected), never on its row index.
//   count     ceil(target / (rows * kv_heads)), clamped to ceil(selected / tile) (each split owns >= 1 slot) and to
//             max_splits(rows) (16; 32 for rows <= 2 where the grid is thinnest).
//   within    the largest count <= count() whose FP32 partials fit `capacity` floats per head.
//   fits      admission of one launch: splits in [1, min(selected, lanes)] (the merge holds one split per lane),
//             dim a whole number of wave lanes and <= 8 per lane, partials and (max, sum) pairs inside their arenas.
// Partials are [head][split][dim] FP32 numerators; statistics are [head * stat_stride + 2 * split] = (max, sum).
struct GroupedSplitK {
    static constexpr unsigned lanes = SplitK::lanes;
    static constexpr unsigned tile = 16U;
    static constexpr unsigned features_per_lane = 8U;
    static constexpr unsigned max_dim = lanes * features_per_lane;
    static constexpr unsigned target_workgroups = 128U;
    static constexpr unsigned narrow_rows = 2U;
    static constexpr unsigned wide_max_splits = 16U;
    static constexpr unsigned narrow_max_splits = 32U;
    static constexpr unsigned max_group = 8U;

    static constexpr unsigned max_splits(unsigned rows) { return rows <= narrow_rows ? narrow_max_splits : wide_max_splits; }

    // Query heads per KV head when the shape admits a grouped workgroup (one wave per query head), else 0.
    static constexpr unsigned group(unsigned attention_heads, unsigned kv_heads) {
        if (kv_heads == 0U || attention_heads % kv_heads != 0U) return 0U;
        const auto g = attention_heads / kv_heads;
        return g != 0U && g <= max_group ? g : 0U;
    }

    static constexpr unsigned count(unsigned rows, unsigned kv_heads, unsigned selected) {
        if (rows == 0U || kv_heads == 0U || selected == 0U) return 0U;
        const auto base = static_cast<unsigned long long>(rows) * kv_heads;
        const auto wanted = (static_cast<unsigned long long>(target_workgroups) + base - 1ULL) / base;
        const auto tiles = selected / tile + (selected % tile != 0U);
        auto splits = wanted < tiles ? static_cast<unsigned>(wanted) : tiles;
        if (splits > max_splits(rows)) splits = max_splits(rows);
        return splits == 0U ? 1U : splits;
    }

    static constexpr unsigned within(unsigned rows, unsigned kv_heads, unsigned selected, unsigned long long capacity,
                                     unsigned dim) {
        const auto splits = count(rows, kv_heads, selected);
        if (splits == 0U || dim == 0U) return 0U;
        const auto room = capacity / dim;
        return room < splits ? static_cast<unsigned>(room) : splits;
    }

    static constexpr bool fits(unsigned splits, unsigned selected, unsigned dim, unsigned long long partial_capacity,
                               unsigned long long stat_stride) {
        return splits != 0U && splits <= selected && splits <= lanes && dim != 0U && dim % lanes == 0U &&
            dim <= max_dim && static_cast<unsigned long long>(splits) * dim <= partial_capacity &&
            2ULL * splits <= stat_stride;
    }

    // FP32 floats per head of a dedicated partial extent: the widest plan's numerators followed by its statistics.
    static constexpr unsigned long long extent_floats_per_head(unsigned dim) {
        return static_cast<unsigned long long>(narrow_max_splits) * dim + 2ULL * narrow_max_splits;
    }

    STRIX_SELECTED_SPLIT_HD static constexpr unsigned boundary(unsigned selected, unsigned splits, unsigned split) {
        return SplitK::boundary(selected, splits, split);
    }
};

STRIX_SELECTED_SPLIT_HD inline float split_weight(float local_max, float merged_max) {
    return local_max == -HUGE_VALF ? 0.0F : ::expf(local_max - merged_max);
}

STRIX_SELECTED_SPLIT_HD inline float split_rescale(float old_sum, float old_max, float new_max) {
    return old_sum == 0.0F ? 0.0F : split_weight(old_max, new_max);
}

STRIX_SELECTED_SPLIT_HD inline float split_add(float weight, float value, float sum) {
    return ::fmaf(weight, value, sum);
}

// A graph's live count is device-owned, but it can never exceed its context or score arena.
constexpr unsigned graph_score_slots(unsigned context, unsigned capacity) {
    return context < capacity ? context : capacity;
}
constexpr std::uint64_t live_score_blocks(unsigned heads, unsigned selected) {
    return static_cast<std::uint64_t>(heads) * selected;
}

}  // namespace strix::attn_core::eager_selected

#undef STRIX_SELECTED_SPLIT_HD
