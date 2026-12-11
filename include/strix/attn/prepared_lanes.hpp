#pragma once

// Decode lanes of a multi-request step for the prepared BF16 attention: the ONE backend-neutral
// lane contract (no device headers). Every backend lowering (CUDA src/cuda/core, HIP
// src/attn_core/prepared_bf16_attention.hpp) and every decode attention form binds this
// descriptor and these launch blocks. Backends may share K/V across cooperating query rows
// when the single-row arithmetic and cache visibility are preserved.
//
// A lane is one query row of its own sequence: its own K/V cache, its own absolute position. The
// packed row images (queries, keys, values, outputs, relative logits, sinks) hold lane l at row l.
// Each launch block holds up to kMaxPreparedBf16Lanes lanes. In the exact path each lane runs the
// arithmetic of its one-row call with the same operands, independently of cohort width and the
// other lanes.

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::attn::lanes {

struct PreparedBf16Lane {
    std::uint16_t* keys;    // [slot][KV head][dim] BF16, this lane's cache
    std::uint16_t* values;  // [slot][KV head][dim] BF16, this lane's cache
    unsigned first_position;
    unsigned cache_slots;
    unsigned wrapped;       // nonzero: slot = absolute position % cache_slots
};

// Optional resident positions for a captured block batch. Cache addresses
// travel in the launch block, while the request frontier can move on replay.
struct DeviceLanePositions {
    const unsigned char* rows = nullptr;
    std::size_t stride = 0U;
    std::size_t offset = 0U;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    unsigned resolve(std::size_t lane, unsigned fallback) const {
        return rows ? *reinterpret_cast<const unsigned*>(rows + lane * stride + offset) : fallback;
    }
};

// A stable layer directory indexed by the slot in each current query row.
struct DeviceLaneCaches {
    const PreparedBf16Lane* directory = nullptr;
    const unsigned char* slots = nullptr;
    std::size_t row_stride = 0U;
    std::size_t slot_stride = 0U;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    PreparedBf16Lane resolve(std::size_t lane) const {
        const auto slot = *reinterpret_cast<const unsigned*>(slots + lane * row_stride);
        return directory[slot * slot_stride];
    }
};

// Bounded so that a launch block travels as a kernel argument (graph-capturable, no descriptor upload).
inline constexpr unsigned kMaxPreparedBf16Lanes = 16U;

// Lane band of the unsplit bidirectional block family (the drafter block store and flash): each grid slice runs the
// single-lane body of its own lane, so the band changes the launch count and never a lane's bits. 64 descriptors keep
// the launch block a by-value kernel argument under the 4 KiB parameter bound shared by CUDA and HIP.
inline constexpr unsigned kMaxPreparedBf16BlockLanes = 64U;
inline constexpr std::size_t kLaunchArgumentBytes = 4096U;

[[nodiscard]] constexpr unsigned launch_count(std::size_t lanes, unsigned band = kMaxPreparedBf16Lanes) noexcept {
    return band == 0U ? 0U : static_cast<unsigned>((lanes + band - 1U) / band);
}

// Lanes [first, first + count) of launch `index`, in caller order (= packed image rows).
struct LaunchRange {
    std::size_t first = 0;
    unsigned count = 0;
};

[[nodiscard]] constexpr LaunchRange launch_range(std::size_t lanes, unsigned index,
                                                 unsigned band = kMaxPreparedBf16Lanes) noexcept {
    const auto first = std::size_t{index} * band;
    if (band == 0U || first >= lanes) return {lanes, 0U};
    const auto left = lanes - first;
    return {first, static_cast<unsigned>(left < band ? left : band)};
}

// One launch's lanes, passed by value: lane i of the block is packed image row first_row + i.
template <unsigned Band>
struct LaneBlockOf {
    static constexpr unsigned band = Band;
    PreparedBf16Lane lane[Band];
    unsigned count;
    unsigned first_row;
};
using LaneBlock = LaneBlockOf<kMaxPreparedBf16Lanes>;
using BlockLaneBlock = LaneBlockOf<kMaxPreparedBf16BlockLanes>;
static_assert(sizeof(BlockLaneBlock) + 512U <= kLaunchArgumentBytes, "the block lane band must stay a kernel argument");

template <unsigned Band = kMaxPreparedBf16Lanes>
[[nodiscard]] inline LaneBlockOf<Band> make_block(std::span<const PreparedBf16Lane> lanes, unsigned index) noexcept {
    LaneBlockOf<Band> block{};
    const auto range = launch_range(lanes.size(), index, Band);
    for (unsigned i = 0; i < range.count; ++i) block.lane[i] = lanes[range.first + i];
    block.count = range.count;
    block.first_row = static_cast<unsigned>(range.first);
    return block;
}

// Every lane writes its own caches: two lanes on one cache would see each other's store before their
// flash, which the one-lane sequence orders differently.
[[nodiscard]] inline bool distinct_lane_caches(std::span<const PreparedBf16Lane> lanes) noexcept {
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (!lanes[i].keys || !lanes[i].values || lanes[i].keys == lanes[i].values) return false;
        for (std::size_t j = 0; j < i; ++j) {
            const auto* k = lanes[j].keys;
            const auto* v = lanes[j].values;
            if (lanes[i].keys == k || lanes[i].keys == v || lanes[i].values == k || lanes[i].values == v) return false;
        }
    }
    return true;
}

// Lanes of one sequence on one cache (the rows of a verify window, each at its own position with its one-row decode
// geometry). The lanes launch stores every lane's row of a block before its flash, while the one-lane sequence stores
// and attends row by row. A lane reads only the positions up to its own, so both orders read the same keys when the
// lanes that share a cache are adjacent with consecutive positions (lane i + 1 at lane i's position + 1) and no store
// of the run reuses a slot that a lane of the run still reads: a linear cache, or a ring (wrapped) with a window and
// cache_slots >= window - 1 + run length (the session window ring reserves window - 1 + max chunk rows). Lanes on
// different caches must not alias, as in distinct_lane_caches; with no shared cache this is distinct_lane_caches.
// `Lane` is any lane descriptor with the PreparedBf16Lane fields (every backend lowering binds this one rule).
template <class Lane = PreparedBf16Lane>
[[nodiscard]] inline bool sequence_lane_caches(std::span<const Lane> lanes, unsigned window) noexcept {
    std::size_t run = 1U;  // Lanes on lane i's cache, ending at lane i.
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.keys || !lane.values || lane.keys == lane.values) return false;
        const bool same = i > 0U && lane.keys == lanes[i - 1U].keys && lane.values == lanes[i - 1U].values;
        if (same) {
            const auto& prior = lanes[i - 1U];
            if (lane.first_position != prior.first_position + 1U || lane.cache_slots != prior.cache_slots ||
                lane.wrapped != prior.wrapped)
                return false;
            ++run;
            if (lane.wrapped != 0U && (window == 0U || std::size_t{lane.cache_slots} < std::size_t{window} - 1U + run))
                return false;
        } else {
            run = 1U;
        }
        for (std::size_t j = 0; j + run <= i; ++j) {  // Lanes before this cache's run.
            const auto* k = lanes[j].keys;
            const auto* v = lanes[j].values;
            if (lane.keys == k || lane.keys == v || lane.values == k || lane.values == v) return false;
        }
    }
    return true;
}

}  // namespace strix::attn::lanes
