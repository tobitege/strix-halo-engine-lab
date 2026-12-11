#pragma once

// Device build of the expert tile plan; bytes identical to strix::moe_core::expert_tile_plan::build_host
// (tests/moe_core/expert_tile_plan_cuda.cu). One CTA of 256 threads, dynamic shared memory 4 * experts * sizeof(unsigned).
// O(A) work for A = rows * top_k assignments (moeport D item e, wave4/merge/moeport-DIFFS.md): shared-memory counts, one
// prefix pass, then ONE warp places the assignments in ascending order (match_any rank inside each 32-assignment chunk),
// so the sorted order is expert asc, assignment asc on every run (the reference implementation ranks by atomic
// arrival order). PDL: wait then trigger at entry (resident_tail::enter, the reference route kernel order).
// Docs: wave4/merge/moeport-SPEC.md

#include <cuda_runtime.h>

#include "moe_core/expert_tile_plan.hpp"
#include "../../resident_tail.cuh"

namespace strix::cuda::core::expert_tile_plan {

namespace etp = strix::moe_core::expert_tile_plan;

inline constexpr unsigned kBuildThreads = 256U;

static __global__ void __launch_bounds__(kBuildThreads)
    build_kernel(const int* __restrict__ ids, unsigned rows, unsigned top_k, unsigned experts, etp::Plan p,
                 unsigned* __restrict__ tiles, unsigned* __restrict__ sorted_assignment, bool overlap) {
    extern __shared__ unsigned smem[];
    unsigned* count = smem;                // per expert: assignments
    unsigned* start = smem + experts;      // per expert: first padded row
    unsigned* tile0 = smem + 2U * experts; // per expert: first plan tile
    unsigned* cursor = smem + 3U * experts;// per expert: next padded row (placement pass)
    const unsigned assignments = rows * top_k;
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    for (unsigned i = threadIdx.x; i < p.rows; i += blockDim.x) sorted_assignment[i] = etp::kEmpty;
    for (unsigned t = threadIdx.x; t < p.max_ctas; t += blockDim.x) {
        tiles[t] = etp::kEmpty;
        tiles[p.max_ctas + t] = 0U;
    }
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) count[e] = 0U;
    __syncthreads();
    for (unsigned a = threadIdx.x; a < assignments; a += blockDim.x) {
        const int id = ids[a];
        if (id >= 0 && static_cast<unsigned>(id) < experts) atomicAdd(&count[id], 1U);  // totals: order-free
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        unsigned base = 0U, live = 0U;
        for (unsigned e = 0; e < experts; ++e) {
            const unsigned n_tiles = (count[e] + p.tile - 1U) / p.tile;
            tile0[e] = live;
            start[e] = cursor[e] = base;
            live += n_tiles;
            base += n_tiles * p.tile;
        }
        tiles[2U * p.max_ctas] = live;
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
        const unsigned n = count[e], base = start[e], n_tiles = (n + p.tile - 1U) / p.tile;
        for (unsigned t = 0; t < n_tiles; ++t) {
            tiles[tile0[e] + t] = e;
            const unsigned end = base + (t + 1U) * p.tile;
            tiles[p.max_ctas + tile0[e] + t] = end < base + n ? end : base + n;
        }
    }
    if (threadIdx.x >= 32U) return;
    // Placement: warp 0 walks the assignments in ascending 32-wide chunks; peers with the same expert take consecutive rows
    // in lane order, the lowest peer advances the expert cursor after every peer has read it.
    const unsigned lane = threadIdx.x;
    for (unsigned chunk = 0; chunk < assignments; chunk += 32U) {
        const unsigned a = chunk + lane;
        const int id = a < assignments ? ids[a] : -1;
        const bool valid = id >= 0 && static_cast<unsigned>(id) < experts;
        const unsigned key = valid ? static_cast<unsigned>(id) : etp::kEmpty;
        const unsigned peers = __match_any_sync(0xffffffffU, key);
        const unsigned below = peers & ((1U << lane) - 1U);
        unsigned at = 0U;
        if (valid) at = cursor[key] + static_cast<unsigned>(__popc(below));
        __syncwarp();
        if (valid) {
            sorted_assignment[at] = a;
            if (below == 0U) cursor[key] += static_cast<unsigned>(__popc(peers));
        }
        __syncwarp();
    }
}

inline cudaError_t build(const int* ids, unsigned rows, unsigned top_k, unsigned experts, etp::Plan p,
                         unsigned* tiles, unsigned* sorted_assignment, cudaStream_t stream) {
    const std::size_t smem = 4U * static_cast<std::size_t>(experts) * sizeof(unsigned);
    return ::strix::cuda_core::resident_tail::launch_step(build_kernel, dim3(1U), dim3(kBuildThreads), smem, stream, ids,
                                                          rows, top_k, experts, p, tiles, sorted_assignment);
}

}  // namespace strix::cuda::core::expert_tile_plan
