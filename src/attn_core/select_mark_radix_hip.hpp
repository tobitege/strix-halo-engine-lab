#pragma once

#include "../ops/topk/key_rank.hpp"

#include <hip/hip_runtime.h>

namespace strix::attn_core::select {

__device__ __forceinline__ std::uint32_t order_key_zero_equal(float x) {
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, x == 0.0F ? 0.0F : x);
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}

// Inclusive block scan of one flag per thread.
template <unsigned NT> __device__ __forceinline__ unsigned block_scan(bool flag, unsigned* wave_tot, unsigned& total) {
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x >> 5U;
    const unsigned mask = static_cast<unsigned>(__ballot(flag));
    const unsigned in_wave = static_cast<unsigned>(__popc(mask & ((2U << lane) - 1U)));
    if (lane == 31U) wave_tot[wave] = static_cast<unsigned>(__popc(mask));
    __syncthreads();
    unsigned before = 0;
    total = 0;
    for (unsigned w = 0; w < NT / 32; ++w) {
        if (w < wave) before += wave_tot[w];
        total += wave_tot[w];
    }
    __syncthreads();
    return before + in_wave;
}
struct OptionalSortedIds {
    const std::uint32_t* ids;
    __host__ __device__ __forceinline__ unsigned operator()(unsigned i) const { return ids ? ids[i] : i; }
};

// Mark the k best of n keys. IDs must ascend with index on the radix path.
// Small rows count ranks directly. Larger rows share the radix passes and tie
// scan, retaining the caller's serial or parallel histogram digit search.
template <unsigned NT, bool Parallel, class Id = ops::topk::IndexId>
__device__ void mark_radix_topk(const std::uint32_t* keys, std::uint32_t n, std::uint32_t k, std::uint8_t* chosen,
                               unsigned* hist, unsigned* wave_tot, std::uint32_t* sh, Id id_at = {}) {
    static_assert(NT % 32 == 0);
    static_assert(NT == 256 || Parallel);
    static_assert(!Parallel || NT >= 256 || 256 % NT == 0);
    const unsigned tid = threadIdx.x;
    if (n <= 256U) {
        for (std::uint32_t i = tid; i < n; i += NT)
            chosen[i] = ops::topk::descending_key_rank(keys, n, i, id_at) < k ? 1U : 0U;
        __syncthreads();
        return;
    }
    std::uint32_t prefix = 0, prefix_mask = 0, need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (unsigned i = tid; i < n; i += NT)
            if ((keys[i] & prefix_mask) == prefix) atomicAdd(&hist[(keys[i] >> shift) & 255U], 1U);
        __syncthreads();
        if constexpr (Parallel) {
            constexpr unsigned D = NT >= 256 ? 1U : 256 / NT;
            const unsigned lane = tid & 31U, wave = tid >> 5U;
            // Thread t owns digits 255 - (t * D + i), i < D: count of keys with digit >= each, by an inclusive scan.
            unsigned h[D], own = 0;
            if (tid * D < 256) {
                for (unsigned i = 0; i < D; ++i) {
                    h[i] = hist[255U - (tid * D + i)];
                    own += h[i];
                }
            }
            unsigned incl = own;
            for (unsigned d = 1; d < 32; d <<= 1U) {
                const unsigned y = static_cast<unsigned>(__shfl_up(static_cast<int>(incl), d, 32));
                if (lane >= d) incl += y;
            }
            if (lane == 31U) wave_tot[wave] = incl;
            __syncthreads();
            if (tid * D < 256) {
                for (unsigned w = 0; w < wave; ++w) incl += wave_tot[w];
                unsigned above = incl - own;  // keys with a larger digit than this thread's first ("above" of the serial search)
                for (unsigned i = 0; i < D; ++i) {
                    if (above < need && above + h[i] >= need) {
                        sh[0] = prefix | ((255U - (tid * D + i)) << shift);
                        sh[1] = need - above;
                    }
                    above += h[i];
                }
            }
        } else {
            if (threadIdx.x == 0) {
                unsigned above = 0, d = 255;
                for (;; --d) {
                    if (above + hist[d] >= need) break;
                    above += hist[d];
                }
                sh[0] = prefix | (d << shift);
                sh[1] = need - above;
            }
        }
        __syncthreads();
        prefix = sh[0];
        need = sh[1];
        prefix_mask |= 255U << shift;
        if constexpr (!Parallel) __syncthreads();
    }
    unsigned ties_before = 0;
    for (std::uint32_t base = 0; base < n; base += NT) {
        const std::uint32_t i = base + tid;
        const std::uint32_t key = i < n ? keys[i] : 0U;
        const bool tie = i < n && key == prefix;
        unsigned tie_total = 0;
        const unsigned tie_rank = ties_before + block_scan<NT>(tie, wave_tot, tie_total);  // inclusive
        if (i < n) chosen[i] = (key > prefix || (tie && tie_rank <= need)) ? 1U : 0U;
        ties_before += tie_total;
    }
    __syncthreads();
}

}  // namespace strix::attn_core::select
