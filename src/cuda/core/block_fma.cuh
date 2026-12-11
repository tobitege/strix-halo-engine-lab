// Shared CUDA core: per-32-K-block FP32 scale epilogue of the m16n8k16 c fragment. The MMA accumulates exact weight
// codes into a block partial; the group scale is applied once to that FP32 partial (acc += scale * partial), so the
// weights are never rounded. Used by mma_tile.cuh (Int8/Int4 codes, Q4_0 tile) and lowprec/row_weight.cuh (W6 q6p32).
#pragma once

#if defined(__CUDACC__) && !defined(__HIPCC__)

namespace strix::cuda::core::mma {

// c fragment (g = lane >> 2, t = lane & 3): c0, c1 = row g, cols 2t, 2t+1; c2, c3 = row g + 8. s0 / s1 scale cols 2t, 2t+1.
__device__ __forceinline__ void block_fma(float (&acc)[4], const float (&blk)[4], float s0, float s1) {
    acc[0] = __fmaf_rn(s0, blk[0], acc[0]);
    acc[1] = __fmaf_rn(s1, blk[1], acc[1]);
    acc[2] = __fmaf_rn(s0, blk[2], acc[2]);
    acc[3] = __fmaf_rn(s1, blk[3], acc[3]);
}

}  // namespace strix::cuda::core::mma

#endif
