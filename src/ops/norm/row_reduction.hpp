#pragma once

#include <cmath>

// Device-only row reductions shared by the portable HIP/CUDA operators.
namespace strix::ops::norm {

// Block barrier policies of the LDS trees. BlockBarrier is __syncthreads (in WGP mode its fence also waits for every
// outstanding global load). LdsBarrier orders LDS only (workgroup fence on the local address space): global loads issued
// before it stay in flight, so a kernel can start a weight round trip and run an LDS reduction under it. Same tree, same
// bits; only what the barrier waits for differs.
struct BlockBarrier {
    __device__ static void sync() { __syncthreads(); }
};
#if defined(__HIPCC__)
struct LdsBarrier {
    __device__ static void sync() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
};
#endif

// The LDS halving tree of ReductionOrder::lane_strided_fma_lds_halving over one block of L lanes: s[l] = part, then
// s[l] = s[l] + s[l + h] for h = L/2 .. 1 (a barrier after each level); every lane returns s[0].
// ReuseScratch may be disabled when the scratch is never written again.
template <unsigned L, class Barrier = BlockBarrier, bool ReuseScratch = true>
__device__ __forceinline__ float lds_halving_sum(float* s, float part) {
    const unsigned l = threadIdx.x;
    s[l] = part;
    Barrier::sync();
    for (unsigned h = L / 2; h > 0; h >>= 1U) {
        if (l < h) s[l] = s[l] + s[l + h];
        Barrier::sync();
    }
    const float r = s[0];
    if constexpr (ReuseScratch) Barrier::sync();
    return r;
}

// A lane holds consecutive values. The backend supplies its butterfly so its
// exchange instructions and operand order are preserved.
template <unsigned Width, unsigned Values, class Reduce>
__device__ __forceinline__ void rmsnorm_contiguous_lane(float (&x)[Values], const float* w, unsigned lane,
                                                       float epsilon, Reduce reduce) {
    float sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < Values; ++i) sum = fmaf(x[i], x[i], sum);
    const float r = 1.0F / sqrtf(reduce(sum) / static_cast<float>(Width) + epsilon);
#pragma unroll
    for (unsigned i = 0; i < Values; ++i) x[i] = (x[i] * r) * w[Values * lane + i];
}

// The same tree at an explicit virtual lane l, for a fused body whose block is not L lanes along x. Lanes l >= L only
// join the barriers (every thread of the block must call it); lanes l < L add exactly the pairs of
// lds_halving_sum<L>, so the result has the same bits.
template <unsigned L>
__device__ __forceinline__ float lds_halving_sum_lanes(float* s, float part, unsigned l) {
    if (l < L) s[l] = part;
    __syncthreads();
    for (unsigned h = L / 2; h > 0; h >>= 1U) {
        if (l < h) s[l] = s[l] + s[l + h];
        __syncthreads();
    }
    const float r = s[0];
    __syncthreads();
    return r;
}

}  // namespace strix::ops::norm
