#pragma once

// Workgroup barrier that orders LDS traffic only.
//
// __syncthreads() is a workgroup fence over every address space: on gfx11 the
// compiler lowers it to s_waitcnt vmcnt(0) lgkmcnt(0) + s_barrier, so every
// global load still in flight (a register ring of weights or activations
// prefetched for a later stage) drains at each barrier and the ring is
// serialised. A kernel whose barrier protects only LDS stores/reads uses this
// helper instead: release/acquire restricted to the "local" address space, so
// the barrier waits on lgkmcnt only and global prefetches stay in flight.
//
// Use it only when no global/scratch memory written by one lane is read by
// another lane of the block after the barrier.

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>

namespace strix::core {

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

}  // namespace strix::core
#endif
