#pragma once

#include "strix/attn/cache_shadow.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DECODE_KV_HD __host__ __device__
#else
#define STRIX_DECODE_KV_HD
#endif

namespace strix::attn::decode_kv {

// A logical page table into a pool shared by both KV planes and their shadows.
// Only admitted positions may be read. The owner keeps their page IDs stable
// until the read completes. A null table selects the contiguous layout.
struct PageMap {
    const std::uint32_t* pages = nullptr;
    unsigned shift = 0U;

    STRIX_DECODE_KV_HD constexpr std::uint64_t page(std::uint64_t position) const {
        return position >> shift;
    }

    STRIX_DECODE_KV_HD constexpr std::uint64_t local(std::uint64_t position) const {
        return position & ((std::uint64_t{1} << shift) - 1U);
    }

    STRIX_DECODE_KV_HD constexpr std::uint64_t row(std::uint64_t position) const {
        return pages ? (std::uint64_t{pages[page(position)]} << shift) + local(position) : position;
    }
};

// Pointer-page representation for pools whose pages are allocated independently.
// A page may hold several planes at different element offsets.
template <unsigned PageRows, class T>
STRIX_DECODE_KV_HD constexpr T* pointer_page_row(T* const* pages, std::size_t plane, unsigned position,
                                               std::size_t stride) {
    static_assert(PageRows != 0U && (PageRows & (PageRows - 1U)) == 0U);
    return pages[position / PageRows] + plane + std::size_t(position % PageRows) * stride;
}

enum class Word16 { bf16, fp16 };

template <Word16 Format>
STRIX_DECODE_KV_HD inline float widen(std::uint16_t bits) {
    if constexpr (Format == Word16::fp16)
        return cache_shadow::F16::decode(bits);
    else
        return cache_shadow::bf16_value(bits);
}

template <Word16 Format>
STRIX_DECODE_KV_HD inline void unpack16(std::uint32_t word, float* out) {
    out[0] = widen<Format>(static_cast<std::uint16_t>(word));
    out[1] = widen<Format>(static_cast<std::uint16_t>(word >> 16U));
}

STRIX_DECODE_KV_HD inline void unpack_int8(std::uint32_t word, float scale, float* out) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 4U; ++i) {
        const auto byte = static_cast<std::uint8_t>(word >> (8U * i));
        out[i] = cache_shadow::Int8G16::decode(__builtin_bit_cast(std::int8_t, byte), scale);
    }
}

// Software pipelining changes the load order. Consumers still apply each term
// in ascending order within its original reduction lane.
template <unsigned Batch, class Fetch, class Apply>
STRIX_DECODE_KV_HD inline void ordered_batches(unsigned first, unsigned step, unsigned count, Fetch fetch, Apply apply) {
    static_assert(Batch > 0U);
    for (unsigned base = first; base < count; base += step * Batch) {
        decltype(fetch(first)) raw[Batch];
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned b = 0; b < Batch; ++b) {
            const unsigned j = base + b * step;
            if (j < count)
                raw[b] = fetch(j);
        }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned b = 0; b < Batch; ++b) {
            const unsigned j = base + b * step;
            if (j < count)
                apply(j, raw[b]);
        }
    }
}

}  // namespace strix::attn::decode_kv

#undef STRIX_DECODE_KV_HD
