#pragma once
// F9 `recur`, gated delta step, trait `wave`: the step's key halving tree (gated_delta_policy.hpp,
// t[l] = t[l] + t[l + h], h = D/2 .. 1) split over kWaveKeyLanes lanes that share one value column.
//
// Lane p (p < kWaveKeyLanes) holds the keys k = p + kWaveKeyLanes * j at slot j. The tree levels h >= kWaveKeyLanes pair
// two keys of the same residue p, so they are the lane's own halving over its slots (slot step h / kWaveKeyLanes);
// after them, tree position p holds lane p's value. The levels h = kWaveKeyLanes / 2 .. 1 are an xor butterfly over the
// lanes: lane p adds the value of lane p ^ h. For p < h that is exactly t[p] + t[p + h]; for p >= h it is
// t[p] + t[p - h], the same two operands as the partner's add (IEEE addition is commutative), so every lane ends with
// the bits of the tree root. Same pairs, same grouping, same rounding: the same bits as the LDS tree of the block form.
// The caller keeps each lane term rounded before the tree (no contraction of a term product into a tree add), as the
// block form does by storing the terms to LDS.
#include "ops/recur/gated_delta_policy.hpp"
#include <cstdint>

// Device and clang compilers unroll the lane's tree; GCC/MSVC host builds (the host test) need no hint.
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(__clang__)
#define STRIX_RECUR_UNROLL _Pragma("unroll")
#else
#define STRIX_RECUR_UNROLL
#endif

namespace strix::ops::recur {
inline constexpr std::uint32_t kWaveLanes = 32;                                // lanes of one wave of the trait
inline constexpr std::uint32_t kWaveKeyLanes = 4;                              // lanes sharing one value column
inline constexpr std::uint32_t kWaveColumns = kWaveLanes / kWaveKeyLanes;      // value columns per wave
inline constexpr std::uint32_t kWaveLaneKeys = kStepThreads / kWaveKeyLanes;   // keys (registers) per lane
static_assert((kWaveKeyLanes & (kWaveKeyLanes - 1U)) == 0U && (kWaveLaneKeys & (kWaveLaneKeys - 1U)) == 0U);
// Same launch as the block form: kStepThreads lanes cover kStepValueTile columns.
static_assert(kWaveColumns * (kStepThreads / kWaveLanes) == kStepValueTile);

// Lane of (key residue p, column c) inside a wave: columns fastest, so the lanes of one residue read contiguous columns.
STRIX_RECUR_HD constexpr std::uint32_t wave_lane(std::uint32_t residue, std::uint32_t column) {
    return residue * kWaveColumns + column;
}
// Lane distance of the butterfly level h (h = kWaveKeyLanes / 2 .. 1): the residue bit h.
STRIX_RECUR_HD constexpr std::uint32_t wave_butterfly_offset(std::uint32_t h) {
    return h * kWaveColumns;
}

// The lane's own tree levels over its N slots, in place; returns slot 0.
template <std::uint32_t N>
STRIX_RECUR_HD inline float lane_halving(float* t) {
    static_assert(N != 0U && (N & (N - 1U)) == 0U);
STRIX_RECUR_UNROLL
    for (std::uint32_t h = N / 2U; h > 0U; h >>= 1U) {
STRIX_RECUR_UNROLL
        for (std::uint32_t j = 0; j < h; ++j) t[j] = t[j] + t[j + h];
    }
    return t[0];
}
}  // namespace strix::ops::recur
