#pragma once

#include "strix/core/rows.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::core {

inline constexpr unsigned kSp4SplitKPanel = 64U;
inline constexpr unsigned kSp4SplitKStage = 128U;
inline constexpr unsigned kSp4SplitKMaxRows = 16U;
inline constexpr unsigned kSp4SplitKMaxSlices = 4U;

inline constexpr unsigned sp4_projection_panels(unsigned columns) noexcept {
    return columns / kSp4SplitKPanel + (columns % kSp4SplitKPanel != 0U);
}

struct Sp4SplitKPlan {
    unsigned slices = 1U;
    std::uint64_t compute_ctas = 0U;  // Single row block (M=1..16).
};

// For a projection group, add the panel counts of the individual members (they are padded separately).
// Target two CTAs per CU with the fewest slices. With fewer K stages, use the largest feasible split.
inline constexpr Sp4SplitKPlan plan_sp4_split_k(unsigned rows, unsigned panels, unsigned k,
                                               unsigned compute_units) noexcept {
    if (rows == 0U || rows > kSp4SplitKMaxRows || panels == 0U || k == 0U || k % kSp4SplitKStage != 0U) return {};
    const auto stages = k / kSp4SplitKStage;
    const unsigned limit = stages >= kSp4SplitKMaxSlices ? kSp4SplitKMaxSlices : (stages >= 2U ? 2U : 1U);
    const auto needed = ::strix::core::rows::occupancy_splits(panels, limit, 2ULL * compute_units);
    const unsigned slices = needed <= 2U ? needed : kSp4SplitKMaxSlices;
    return {slices, std::uint64_t{panels} * slices};
}

// The epilogue is the ascending FP32 sum followed by one tensor scale. The S=1 case preserves the chain's store.
template <unsigned Slices>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr float reduce_sp4_split_k(const float* first, std::size_t stride, float outer) noexcept {
    static_assert(Slices == 1U || Slices == 2U || Slices == 4U);
    float sum = *first;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned s = 1U; s < Slices; ++s) sum += first[std::size_t{s} * stride];
    return sum * outer;
}

inline constexpr std::size_t sp4_split_k_partial_floats(unsigned rows, unsigned panels, unsigned slices) noexcept {
    return slices > 1U ? std::size_t{rows} * panels * kSp4SplitKPanel * slices : 0U;
}

// A caller can reserve once for its widest group and largest live row block before stream/graph submission.
inline constexpr std::size_t sp4_split_k_workspace_floats(unsigned max_rows, unsigned max_panels,
                                                         unsigned compute_units) noexcept {
    if (compute_units == 0U) return 0U;
    const unsigned rows = max_rows < kSp4SplitKMaxRows ? max_rows : kSp4SplitKMaxRows;
    const auto limit = 2ULL * compute_units - 1ULL;
    const auto panels = max_panels < limit ? max_panels : static_cast<unsigned>(limit);
    return sp4_split_k_partial_floats(rows, panels, kSp4SplitKMaxSlices);
}

// The caller owns a device span disjoint from the activation, weights and outputs until the stream completes.
// Sequential calls on that stream can reuse it, including graph capture and replay.
struct Sp4SplitKWorkspace {
    unsigned compute_units{};
    std::span<float> partials{};
};

}  // namespace strix::core
