#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace strix::cuda::core {

// Disk and session buffers carry 16-bit words independently of the storage
// type. Resolve the conversion ahead of launch, including in graph capture.
template <bool Fp16>
__device__ __forceinline__ float decode_kv16(std::uint16_t raw) {
    if constexpr (Fp16) return __half2float(__ushort_as_half(raw));
    return __uint_as_float(static_cast<unsigned>(raw) << 16U);
}

template <bool Fp16, bool High>
__device__ __forceinline__ float decode_kv16_pair(std::uint32_t raw) {
    if constexpr (Fp16) return decode_kv16<true>(static_cast<std::uint16_t>(High ? raw >> 16U : raw));
    return __uint_as_float(High ? raw & 0xffff0000U : raw << 16U);
}

} // namespace strix::cuda::core
