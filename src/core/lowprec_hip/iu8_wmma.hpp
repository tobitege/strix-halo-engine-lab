#pragma once

#include "strix/hip/legacy_intrinsics.hpp"

namespace strix::core::iu8_wmma {
using Fragment = int __attribute__((ext_vector_type(4)));
using Accumulator = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Accumulator signed_k16(Fragment a, Fragment b, Accumulator acc) {
    return STRIX_HIP_WMMA_IU8(true, a, true, b, acc, false);
}
}  // namespace strix::core::iu8_wmma
