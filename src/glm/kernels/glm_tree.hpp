#pragma once
#include <hip/hip_runtime.h>

#include "glm/kernels/glm_tree_cols.hpp"

namespace strix::glm::detail {

// The same R2 tree over 128 participants with 2 barriers instead of 9 (kTr, 2a''): participants store s[idx]; barrier;
// wave 0 lane l forms levels 64 and 32 exactly as the halving loop does, (s[l] + s[l + 64]) + (s[l + 32] + s[l + 96]),
// then levels 16 .. 1 by shuffle-down (lane l < h: x_l + x_{l + h}, lower index left); lane 0 stores the sum to *res;
// barrier; everyone reads *res. Reuse: the next call's input stores to s precede its first barrier but follow this
// call's second barrier, before which wave 0 finished reading s; the next call's *res store follows its own first
// barrier, which every reader of this call's *res has passed (review).
__device__ __forceinline__ float tree128_w0(float* s, float* res, unsigned idx, bool on, float part) {
    if (on) s[idx] = part;
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned l = threadIdx.x;
        float x = (s[l] + s[l + 64]) + (s[l + 32] + s[l + 96]);
#pragma unroll
        for (unsigned h = 16; h > 0; h >>= 1U) {
            const float o = __shfl_down(x, h, 32);
            x = x + o;
        }
        if (l == 0) *res = x;
    }
    __syncthreads();
    return *res;
}

// tree128_w0 for NC independent sums at once (no barrier inside; the caller brackets it). a[c * 128 + i] holds
// participant i's term of sum c. 32-lane group g = idx / 32 reduces sums g * NC / 4 .. + NC / 4 - 1, each with exactly
// tree128_w0's order: lane l forms (a[l] + a[l + 64]) + (a[l + 32] + a[l + 96]), then levels 16 .. 1 by shuffle-down
// (lower index left); lane 0 stores sum c to res[c]. Bitwise equal to NC calls of tree128_w0, with no per-sum barrier.
template <unsigned NC>
__device__ __forceinline__ void tree128_w0_cols(const float* a, float* res, unsigned idx) {
    static_assert(NC % 4 == 0, "four 32-lane groups share the sums");
    const unsigned g = idx >> 5U, l = idx & 31U;
#pragma unroll
    for (unsigned j = 0; j < NC / 4; ++j) {
        const unsigned c = tree128_cols_sum(g, j, NC);
        const float* s = a + c * 128U;
        float x = (s[l] + s[l + 64]) + (s[l + 32] + s[l + 96]);
#pragma unroll
        for (unsigned h = 16; h > 0; h >>= 1U) {
            const float o = __shfl_down(x, h, 32);
            x = x + o;
        }
        if (l == 0) res[c] = x;
    }
}

}  // namespace strix::glm::detail
