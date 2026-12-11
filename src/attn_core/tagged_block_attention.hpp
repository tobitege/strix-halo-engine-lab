#pragma once

// Block rows over a position-tagged FP32 context ring: chunked two-pass attention, HIP bodies.
// Home: shared (attn_core). Plan: strix/attn/tagged_block_plan.hpp. Schedule and reduction trees: attn_core/chunk_decode.hpp
// (the F4 form). Bound by the declared FP32 policy of the block-diffusion drafter (spec/dflash_f32_resident.hpp).
//
// Contract (bits depend on exactly this):
//   - block row r of query head h (position anchor + r) reads context position j < anchor from ring slot j % kWindow, whose
//     tag must equal j (otherwise failure bit 2 and the key counts as absent), and block row j - anchor otherwise;
//   - visible positions: Plan::first(anchor, r) .. anchor + kBlock - 1 (query-relative left edge, every block row);
//   - scores: the chunk_decode runtime-width chain over head_dim, wave reduction by shfl_down 16..1, then x * kScale with
//     a finite check (failure bit 1); chunk c covers base + c * kChunk ..;
//   - row maximum: ordered_maximum over the chunk maxima from the row's first chunk; partials e = Policy::exp(s - max),
//     denominator and numerators in ascending position; merge: ordered sums in ascending chunk order, then numerator /
//     denominator, every value checked finite.
// Policy: using Plan = attn::tagged_block::Plan<Window, Block, chunk_decode::kChunk>; static constexpr unsigned kGroup
// (query heads per KV head); static constexpr float kScale; __device__ static float exp(float).
// Scratch (floats): scores [kBlock * heads][chunks * kChunk]; maxima [kBlock * heads * (chunks + 1)];
// partials [kBlock * heads][chunks][head_dim + 1]; chunks <= Plan::max_chunks().

#include <hip/hip_runtime.h>

#include "attn_core/chunk_decode.hpp"
#include "strix/attn/tagged_block_plan.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::attn_core::tagged_block {

namespace chunked = attn_core::chunk_decode;

struct Read {
    const float* k;         // ring keys [kWindow][width] of this layer
    const float* v;         // ring values [kWindow][width]
    const std::uint64_t* tags;  // [kWindow] absolute position held by each slot
    const float* block_k;   // block keys [kBlock][width]
    const float* block_v;
    std::uint64_t anchor, base;
    unsigned heads, dim, width, chunks;
};

namespace detail {

__device__ inline void finite(float x, unsigned* failure) {
    if ((__builtin_bit_cast(unsigned, x) & 0x7f800000U) == 0x7f800000U) atomicOr(failure, 1U);
}
__device__ inline float sum_wave(float x) {
    for (unsigned d = 16; d; d >>= 1U) x = x + __shfl_down(x, d, 32);
    return __shfl(x, 0, 32);
}
template <class P>
__device__ std::uint64_t first(Read r, unsigned row) {
    return P::Plan::first(r.anchor, row);
}
template <class P>
__device__ const float* at(Read r, std::uint64_t p, bool value, unsigned* failure) {
    if (p >= r.anchor) return (value ? r.block_v : r.block_k) + (p - r.anchor) * r.width;
    if (r.tags[p % P::Plan::kWindow] != p) { atomicOr(failure, 2U); return nullptr; }
    return (value ? r.v : r.k) + (p % P::Plan::kWindow) * r.width;
}
// Key source of the shared runtime-width score chain: block rows from the anchor on, ring rows before it.
template <class P>
struct Keys {
    const Read& r;
    unsigned* failure;
    std::uint64_t first, last;
    unsigned kv_offset, dim;
    __device__ const float* key(std::uint64_t p) const { return at<P>(r, p, false, failure); }
    __device__ float reduce(float x) const { return sum_wave(x); }
    __device__ std::size_t index(std::uint64_t p) const { return std::size_t(p - r.base); }
    __device__ float finish(float x) const {
        x = x * P::kScale;
        finite(x, failure);
        return x;
    }
};

}  // namespace detail

// Scores are packed relative to an absolute chunk boundary. Rows differ only in their left mask; the context/block
// boundary never splits a partial sum.
template <class P>
__global__ void score_kernel(const float* q, Read r, float* scores, float* maxima, unsigned* failure) {
    constexpr unsigned chunk = chunked::kChunk;
    const unsigned rh = blockIdx.y, row = rh / r.heads, head = rh % r.heads;
    const auto begin = r.base + std::uint64_t(blockIdx.x) * chunk;
    detail::Keys<P> src{r, failure, detail::first<P>(r, row), r.anchor + P::Plan::kBlock - 1U, (head / P::kGroup) * r.dim,
                        r.dim};
    chunked::score_chunk<0U, false>(q + std::size_t(rh) * r.dim, begin, src, scores + std::size_t(rh) * r.chunks * chunk,
                                    nullptr, &maxima[std::size_t(rh) * r.chunks + blockIdx.x]);
}
template <class P>
__global__ void max_kernel(Read r, float* maxima) {
    if (threadIdx.x) return;
    const auto start = (detail::first<P>(r, blockIdx.x / r.heads) - r.base) / chunked::kChunk;
    maxima[std::size_t(P::Plan::kBlock * r.heads) * r.chunks + blockIdx.x] =
        chunked::ordered_maximum(maxima + std::size_t(blockIdx.x) * r.chunks, start, r.chunks - 1U, 1U);
}
template <class P>
__global__ void partial_kernel(Read r, const float* scores, const float* maxima, float* partials, unsigned* failure) {
    constexpr unsigned chunk = chunked::kChunk;
    const unsigned rh = blockIdx.y, row = rh / r.heads, head = rh % r.heads;
    const auto chunk_begin = r.base + std::uint64_t(blockIdx.x) * chunk;
    const auto begin = max(chunk_begin, detail::first<P>(r, row)), end = min(chunk_begin + chunk, r.anchor + P::Plan::kBlock);
    __shared__ float e[chunk];
    const float m = maxima[std::size_t(P::Plan::kBlock * r.heads) * r.chunks + rh];
    for (auto p = begin + threadIdx.x; p < end; p += blockDim.x) {
        const float delta = scores[std::size_t(rh) * r.chunks * chunk + p - r.base] - m;
        detail::finite(delta, failure);
        e[p - chunk_begin] = P::exp(delta);
    }
    __syncthreads();
    float* out = partials + (std::size_t(rh) * r.chunks + blockIdx.x) * (r.dim + 1U);
    if (!threadIdx.x) {
        const float denominator = chunked::chunk_denominator(e, chunk_begin, begin, end);
        out[r.dim] = denominator;
        detail::finite(denominator, failure);
    }
    for (unsigned d = threadIdx.x; d < r.dim; d += blockDim.x) {
        const float numerator = chunked::chunk_numerator<1U>(
            e, chunk_begin, begin, end, [&](std::uint64_t p) { return detail::at<P>(r, p, true, failure); },
            (head / P::kGroup) * r.dim + d);
        out[d] = numerator;
        detail::finite(numerator, failure);
    }
}
template <class P>
__global__ void merge_kernel(Read r, const float* partials, float* out, unsigned* failure) {
    const auto start = (detail::first<P>(r, blockIdx.x / r.heads) - r.base) / chunked::kChunk;
    const float* merged = partials + std::size_t(blockIdx.x) * r.chunks * (r.dim + 1U);
    const float denominator = chunked::ordered_sum<1>(merged + r.dim, start, r.chunks - 1U, r.dim + 1U);
    for (unsigned d = threadIdx.x; d < r.dim; d += blockDim.x) {
        const float numerator = chunked::ordered_sum<1>(merged + d, start, r.chunks - 1U, r.dim + 1U);
        const float value = numerator / denominator;
        out[std::size_t(blockIdx.x) * r.dim + d] = value;
        detail::finite(value, failure);
    }
}

// The four passes of one layer's block attention on `stream`; q [kBlock][heads][dim] -> out [kBlock][heads][dim].
template <class P>
inline hipError_t enqueue(const float* q, const Read& r, float* scores, float* maxima, float* partials, float* out,
                          unsigned* failure, hipStream_t stream) {
    static_assert(P::Plan::kChunk == chunked::kChunk, "tagged block attention: plan chunk != chunk_decode chunk");
    if (r.chunks == 0U || r.chunks > P::Plan::max_chunks()) return hipErrorInvalidValue;
    const unsigned rows = P::Plan::kBlock * r.heads;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(score_kernel<P>), dim3(r.chunks, rows), dim3(128), 0, stream, q, r, scores, maxima,
                       failure);
    if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(max_kernel<P>), dim3(rows), dim3(32), 0, stream, r, maxima);
    if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(partial_kernel<P>), dim3(r.chunks, rows), dim3(128), 0, stream, r,
                       static_cast<const float*>(scores), static_cast<const float*>(maxima), partials, failure);
    if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(merge_kernel<P>), dim3(rows), dim3(128), 0, stream, r,
                       static_cast<const float*>(partials), out, failure);
    return hipGetLastError();
}

}  // namespace strix::attn_core::tagged_block
