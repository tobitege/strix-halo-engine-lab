#pragma once
// Shared small-row GEMV core for decode: out[r][o] = sum_k W[o][k] * A[r][k]
// for R activation rows (1..16) that share one sweep over the weights.
//
// Two sweeps over 16-weight chunks, shared as textual bodies (a kernel includes
// one and binds its operand, lane sum and epilogue; see the .inc headers):
//   gemv_rows_direct.inc  each wave loads its own activations and shares them
//                         between its T outputs: A is read once per T outputs.
//   gemv_rows_staged.inc  the block stages the next 32 chunks of every row in
//                         LDS and all Waves * T outputs share that copy: A is
//                         read once per Waves * T outputs.
// Both keep one arithmetic contract: accumulator (stream, output, row, lane)
// starts at +0 and visits chunks lane, lane + 32, ... in ascending order, the
// 16 elements of a chunk in ascending order, as acc = acc + weight *
// activation in FP32. The schedules only change where the activations come
// from and how many outputs share them, so they give the same bits.
//
// Families with another lane topology (q8_rows: eight leaves per lane) keep
// their own products and build the same stepped sweep from stage_window() and
// stepped() below. Admission is by measured geometry (rows, K, N) in each
// family's launcher.
#include <cstddef>
#include <cstdint>
#if defined(__HIP__) || defined(__HIPCC__)
#include "lds_barrier.hpp"
#include "strix/hip_wave32_dpp.hpp"
#elif defined(__CUDACC__)
#include "cuda/core/reduce.cuh"
#endif

namespace strix::core::gemv_rows {

inline constexpr unsigned max_rows = 16U;
inline constexpr std::size_t lds_limit = 65536U;
// LDS bytes of the staged sweep: rows x 4 float4 groups x 32 lanes per buffer.
constexpr std::size_t stage_bytes(unsigned rows, unsigned buffers) { return std::size_t(buffers) * rows * 4U * 32U * 16U; }

// Two full virtual-256 chunks. One wave owns one output and retains its two
// coefficient vectors while walking activation row pairs.
struct ShortQ8 {
    static constexpr unsigned leaves = 8U, lanes = 32U, chunk = leaves * lanes;
    static constexpr unsigned chunks = 2U, width = chunks * chunk, waves = 4U, row_batch = 2U;

    static constexpr bool row_count(unsigned rows) {
        return rows == 1U || rows == 2U || rows == 4U || rows == 8U;
    }

    template <class Fma>
#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
    __device__ __forceinline__
#endif
    static void accumulate(float* partial, const float (&coefficient)[chunks][leaves],
                           const float (&activation)[chunks][leaves], Fma fma) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned leaf = 0; leaf < leaves; ++leaf) {
            fma(partial[leaf], coefficient[0][leaf], activation[0][leaf]);
            fma(partial[leaf], coefficient[1][leaf], activation[1][leaf]);
        }
    }
};

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
inline constexpr unsigned wave_size = 32U;

// Direct sweeps can bind a different chunk width and arithmetic. Each lane's
// visitor keeps its own accumulators and visits its chunks in ascending K.
template <unsigned Chunk, class Visit>
__device__ __forceinline__ void lane_chunks(unsigned width, unsigned lane, const Visit& visit) {
    for (unsigned k = Chunk * lane; k < width; k += Chunk * wave_size) visit(k);
}

#if defined(__HIP__) || defined(__HIPCC__)
// peer + own with the partner lane's value as src0 on gfx1151. A plain add is
// commutative to the compiler, which picks the operand order per kernel (VOPD
// pairing, register allocation; the xor 1 exchange does not always fold into a
// DPP add). On NaN + NaN the hardware keeps one operand's payload, so that order
// decides the result bits. Finite and infinite sums are unchanged (IEEE add
// commutes). EXACT non-finite canonicalisation:
// docs/architecture/06-quantization-and-numerics.md.
__device__ __forceinline__ float add_peer_first(float peer, float own) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
    float sum;
    asm("v_add_f32 %0, %1, %2" : "=v"(sum) : "v"(peer), "v"(own));
    return sum;
#else
    return peer + own;
#endif
}
#endif

// Lane sum xor 16, 8, 4, 2, 1. The R1 HIP host option may pin the otherwise compiler-chosen NaN order.
__device__ __forceinline__ float butterfly_sum(float value, [[maybe_unused]] bool canonical_lanes = false) {
#if defined(__HIP__) || defined(__HIPCC__)
    if (canonical_lanes) {
        value = add_peer_first(hip_wave32_dpp::xor32<16>(value), value);
        value = add_peer_first(hip_wave32_dpp::xor32<8>(value), value);
        value = add_peer_first(hip_wave32_dpp::xor32<4>(value), value);
        value = add_peer_first(hip_wave32_dpp::xor32<2>(value), value);
        return add_peer_first(hip_wave32_dpp::xor32<1>(value), value);
    }
    value += hip_wave32_dpp::xor32<16>(value);
    value += hip_wave32_dpp::xor32<8>(value);
    value += hip_wave32_dpp::xor32<4>(value);
    value += hip_wave32_dpp::xor32<2>(value);
    return value + hip_wave32_dpp::xor32<1>(value);
#else
    return cuda::core::butterfly(value);
#endif
}
#endif

#if defined(__HIP__) || defined(__HIPCC__)
// LDS slot of vector v (16 bytes) of a row inside one step window: each row's
// window stays contiguous.
struct RowRuns {
    unsigned vectors;
    __device__ unsigned operator()(unsigned row, unsigned v) const { return row * vectors + v; }
};
// The block copies window `step` (Vectors 16-byte vectors per row) of every row
// into LDS; source(r) is row r as a pointer to Vec, `total` its vector count.
template <unsigned Rows, unsigned Vectors, unsigned Threads, class Vec, class Source, class Layout>
__device__ __forceinline__ void stage_window(Vec* lds, const Source& source, unsigned step, unsigned total,
                                             const Layout& layout) {
    for (unsigned i = threadIdx.x; i < Rows * Vectors; i += Threads) {
        const unsigned r = i / Vectors, v = i % Vectors, at = step * Vectors + v;
        if (at < total)
            lds[layout(r, v)] = source(r)[at];
    }
}
// The barrier protocol of a stepped sweep. stage(step, buffer) fills a window,
// consume(step, buffer) reads it. Two buffers: the next window is staged while
// this one is consumed (one barrier per step). One buffer: half the LDS, two
// barriers per step. Every thread of the block must call this with equal steps.
template <unsigned Buffers, class Stage, class Consume>
__device__ __forceinline__ void stepped(unsigned steps, const Stage& stage, const Consume& consume) {
    static_assert(Buffers == 1U || Buffers == 2U);
    stage(0U, 0U);
    __syncthreads();
    for (unsigned step = 0; step < steps; ++step) {
        if (Buffers == 2U && step + 1U < steps)
            stage(step + 1U, (step + 1U) & 1U);
        consume(step, Buffers == 2U ? step & 1U : 0U);
        if (step + 1U < steps) {
            __syncthreads();
            if (Buffers == 1U) {
                stage(step + 1U, 0U);
                __syncthreads();
            }
        }
    }
}
#endif // HIP device code
} // namespace strix::core::gemv_rows
