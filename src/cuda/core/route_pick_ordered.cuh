#pragma once

#include "reduce.cuh"

#include <cmath>

namespace strix::cuda::core {

// In a sequential scan, a NaN key wins only when it is the first
// untaken expert. Otherwise compare non-NaN keys, breaking ties by ID.
template <unsigned ExpertsPerLane>
__device__ __forceinline__ std::uint32_t ordered_route_pick(
    const float (&key)[ExpertsPerLane], std::uint32_t experts, std::uint32_t taken, std::uint32_t lane) {
    static_assert(ExpertsPerLane <= 32U);
    constexpr unsigned full_mask = 0xffffffffU;
    std::uint32_t first = 0xffffffffU, best_i = 0xffffffffU;
    float first_v = 0.0F, best_v = -INFINITY;
    bool have = false;
#pragma unroll
    for (std::uint32_t t = 0; t < ExpertsPerLane; ++t) {
        const std::uint32_t e = lane + 32U * t;
        if (e >= experts || (taken >> t) & 1U) continue;
        if (first == 0xffffffffU) { first = e; first_v = key[t]; }
        if (key[t] != key[t]) continue;
        if (!have || better(key[t], e, best_v, best_i)) { best_v = key[t]; best_i = e; have = true; }
    }
    // warp: the lowest first index (with its key), and the best non-NaN candidate
    for (unsigned d = 16U; d; d >>= 1U) {
        const std::uint32_t of = __shfl_xor_sync(full_mask, first, d);
        const float ofv = __shfl_xor_sync(full_mask, first_v, d);
        if (of < first) { first = of; first_v = ofv; }
        const std::uint32_t oi = __shfl_xor_sync(full_mask, best_i, d);
        const float ov = __shfl_xor_sync(full_mask, best_v, d);
        const bool oh = __shfl_xor_sync(full_mask, have ? 1 : 0, d) != 0;
        if (oh && (!have || better(ov, oi, best_v, best_i))) { best_v = ov; best_i = oi; have = true; }
    }
    return first_v != first_v || !have ? first : best_i;
}

}  // namespace strix::cuda::core
