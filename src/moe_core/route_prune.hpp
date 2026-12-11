#pragma once
// RoutePrune: opt-in route policy shared by the routed-MoE engines. After the router has written a row's top-k expert ids
// and route weights, and before the route plan (CSR) is built, the assignments whose weight is negligible are removed:
// their weight becomes exactly 0, the planner leaves them out, and every kernel that walks the plan (gate/up, down,
// tiles) sees fewer assignments. The ordered merge of a pruned call skips zero-weight slots (their raw dots are stale).
// The policy is order-free (a slot's fate depends on the row's weights only, ties broken by the lower slot), so it is the
// same for routers that emit slots by rank and routers that emit them by expert id. mode off = no launch, no change.
#include "strix/moe_route_prune.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <cstddef>

namespace strix::moe_core {

#if defined(__HIPCC__)

// RoutePrune{mode, value, renorm} (strix/moe_route_prune.hpp): relative keeps w >= value * row sum; top_p keeps the best
// slots until their mass reaches value * row sum; cap keeps the `value` best slots; the best slot is always kept;
// renorm scales the kept weights so the row keeps its original weight sum.

// One thread per row over strided weight rows (row r at base + r * stride bytes, k floats).
// (A template so the header can be included by several translation units.)
template <unsigned Threads = 256U>
__global__ __launch_bounds__(Threads) void route_prune_kernel(float* base, unsigned long long stride, unsigned rows, unsigned k,
                                                               RoutePrune p) {
    const unsigned r = blockIdx.x * Threads + threadIdx.x;
    if (r >= rows) return;
    float* const w = reinterpret_cast<float*>(reinterpret_cast<char*>(base) + r * stride);
    float sum, kept;
    const unsigned mask = route_prune_keep(w, k, p, sum, kept);
    const float scale = route_prune_scale(p, sum, kept);
    for (unsigned s = 0; s < k; ++s) {
        if (!(mask >> s & 1U)) w[s] = 0.0F;
        else if (p.renorm) w[s] = w[s] * scale;
    }
}

// rows > 0, k <= 32, p.active(). Ordered on `stream` after the router and before the route plan.
inline hipError_t enqueue_route_prune(float* base, unsigned long long stride, unsigned rows, unsigned k, RoutePrune p,
                                      hipStream_t stream) {
    route_prune_kernel<256U><<<(rows + 255U) / 256U, 256, 0, stream>>>(base, stride, rows, k, p);
    return hipGetLastError();
}

#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
template <unsigned Threads = 64U>
__global__ __launch_bounds__(Threads) void route_prune_pack_kernel(
    const unsigned* ids, const float* weights, unsigned* status, unsigned rows, unsigned top_k,
    unsigned cap, RoutePrune prune, unsigned* packed_ids, float* packed_weights) {
    const unsigned row = blockIdx.x * Threads + threadIdx.x;
    if (row >= rows || status[row] != 0U) return;
    const auto source = std::size_t{row} * top_k;
    const auto target = std::size_t{row} * cap;
    if (!route_prune_pack_cap(ids + source, weights + source, top_k, cap, prune,
                             packed_ids + target, packed_weights + target))
        status[row] = 1U;
}

#if defined(__HIPCC__)
using RoutePruneStream = hipStream_t;
using RoutePruneStatus = hipError_t;
#else
using RoutePruneStream = cudaStream_t;
using RoutePruneStatus = cudaError_t;
#endif

// Disjoint packed rows, ordered after route selection or replay on the same stream.
inline RoutePruneStatus enqueue_route_prune_cap(
    const unsigned* ids, const float* weights, unsigned* status, unsigned rows, unsigned top_k,
    unsigned cap, RoutePrune prune, unsigned* packed_ids, float* packed_weights, RoutePruneStream stream) {
    if (rows == 0U || top_k > 32U || cap == 0U || cap >= top_k ||
        prune.mode != RoutePrune::cap || prune.value != static_cast<float>(cap)) {
#if defined(__HIPCC__)
        return hipErrorInvalidValue;
#else
        return cudaErrorInvalidValue;
#endif
    }
    route_prune_pack_kernel<<<1U + (rows - 1U) / 64U, 64, 0, stream>>>(
        ids, weights, status, rows, top_k, cap, prune, packed_ids, packed_weights);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}
#endif

}  // namespace strix::moe_core
