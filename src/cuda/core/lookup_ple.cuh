#pragma once

#include "strix/ple_table.hpp"
#include "cuda/weight/ggml_sources.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strix::cuda::core::lookup {

namespace detail {
static __constant__ std::int8_t d_iq4_codebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ std::uint16_t ple_bf16(float value) {
    const auto bits = __float_as_uint(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

// One thread per output element (token, head, feature).
template <std::uint32_t Type, unsigned Heads, unsigned HeadDim,
          std::uint64_t BlockBytes = ple_stored_row_bytes(Type, 32U)>
__global__ void ple_gather_kernel(const std::uint8_t* __restrict__ table, std::uint64_t table_rows,
    const std::uint64_t* __restrict__ row_ids, std::uint32_t rows, std::uint16_t* __restrict__ out, std::uint64_t out_stride,
    std::uint32_t* status) {
    constexpr unsigned width = Heads * HeadDim;
    const std::uint64_t t = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<std::uint64_t>(rows) * width) return;
    const std::uint64_t r = t / width;
    const std::uint32_t c = static_cast<std::uint32_t>(t % width), h = c / HeadDim, e = c % HeadDim;
    const std::uint64_t id = row_ids[r * Heads + h];
    std::uint16_t value = 0;
    if (id >= table_rows) { if (status) atomicOr(status, 2U); }
    else {
        constexpr auto row_bytes = BlockBytes * (HeadDim / 32U);
        const auto* row = table + id * row_bytes;
        if constexpr (Type == quant::t_bf16) {
            value = quant::detail::u16(row + e * 2U);
        } else if constexpr (Type == quant::t_q5_1) {
            const auto* block = row + (e / 32U) * BlockBytes;
            const auto d = quant::detail::u16(block), m = quant::detail::u16(block + 2);
            if (status && ((d & 0x7c00U) == 0x7c00U || (m & 0x7c00U) == 0x7c00U)) atomicOr(status, 1U);
            value = ple_bf16(quant::detail::q5_1_element(block, e % 32U));
        } else if constexpr (Type == quant::t_q8_0) {
            const auto* block = row + (e / 32U) * BlockBytes;
            const auto scale = quant::detail::u16(block);
            if (status && (scale & 0x7c00U) == 0x7c00U) atomicOr(status, 1U);
            const float d = __half2float(__ushort_as_half(scale));   // exact widening; int8 x fp16 is exact in f32
            value = ple_bf16(__fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(block[2U + e % 32U]))));
        } else {
            const std::uint8_t* blk = row + (e / 32U) * 18U;
            const std::uint32_t w = e % 32U;
            const auto scale = static_cast<unsigned short>(blk[0] | (blk[1] << 8U));
            const float d = __half2float(__ushort_as_half(scale));   // exact widening
            if ((scale & 0x7c00U) == 0x7c00U && status) atomicOr(status, 1U);
            const std::uint8_t p = blk[2U + w % 16U];
            const std::uint8_t code = w < 16U ? (p & 0x0fU) : (p >> 4U);
            value = ple_bf16(__fmul_rn(d, static_cast<float>(d_iq4_codebook[code])));
        }
    }
    out[r * out_stride + c] = value;
}
}  // namespace detail

// The indices address independent head rows. The output is one concatenated
// BF16 row per token. Status bits report an invalid scale or minimum (1)
// and an out-of-range row (2).
template <unsigned Heads, unsigned HeadDim>
cudaError_t enqueue_ple_heads(std::uint32_t type, const std::uint8_t* table, std::uint64_t table_rows,
    const std::uint64_t* row_ids, std::uint32_t rows, std::uint16_t* out, std::uint64_t out_stride,
    std::uint32_t* status, cudaStream_t stream) {
    static_assert(Heads > 0 && HeadDim > 0 && HeadDim % 32U == 0U);
    if (!rows) return cudaSuccess;
    constexpr unsigned width = Heads * HeadDim;
    const std::uint64_t n = static_cast<std::uint64_t>(rows) * width;
    const auto grid = static_cast<unsigned>((n + 255U) / 256U);
    const auto launch = [&]<std::uint32_t Type>() {
        detail::ple_gather_kernel<Type, Heads, HeadDim><<<grid, 256, 0, stream>>>(table, table_rows, row_ids, rows, out, out_stride, status);
    };
    switch (type) {
    case quant::t_iq4_nl: launch.template operator()<quant::t_iq4_nl>(); break;
    case quant::t_q5_1: launch.template operator()<quant::t_q5_1>(); break;
    case quant::t_q8_0: launch.template operator()<quant::t_q8_0>(); break;
    case quant::t_bf16: launch.template operator()<quant::t_bf16>(); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::lookup
