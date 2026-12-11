#pragma once

#include <hip/hip_runtime.h>

namespace strix::core {

// Every thread participates after publishing its stores. The ticket chain
// acquires earlier blocks' releases. Broadcast the winner before it reads
// back the payload. No block waits for an unscheduled producer.
__device__ __forceinline__ bool hip_last_arrival(unsigned* ticket, unsigned producers) {
    __shared__ bool last;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0U)
        last = __hip_atomic_fetch_add(ticket, 1U, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == producers - 1U;
    __syncthreads();
    if (last) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return last;
}

}  // namespace strix::core
