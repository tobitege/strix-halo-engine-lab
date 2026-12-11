#pragma once

#include "lds_tree.cuh"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::row_math {

// The lane-strided FMA norm with a shared-memory halving tree and BF16 gain.
// Reuse orders the final scratch read before any subsequent writes to it.
template <bool OrderedReuse>
__device__ __forceinline__ void rms_bf16_halving_row(const float* x, const std::uint16_t* gain, float* y,
                                                    unsigned width, float epsilon, bool double_root,
                                                    float* squares) {
    constexpr unsigned threads = 256;
    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    float partial = 0.0F;
    for (unsigned i = threadIdx.x; i < width; i += threads) {
        const float v = x[row + i];
        partial = __fmaf_rn(v, v, partial);
    }
    const float sum = lds_tree<threads, OrderedReuse>(squares, partial);
    const float arg = sum / static_cast<float>(width) + epsilon;
    const float root = double_root ? static_cast<float>(__dsqrt_rn(static_cast<double>(arg))) : sqrtf(arg);
    const float scale = 1.0F / root;
    for (unsigned i = threadIdx.x; i < width; i += threads) {
        y[row + i] = (x[row + i] * scale) * __uint_as_float(static_cast<std::uint32_t>(gain[i]) << 16U);
    }
}

}  // namespace strix::cuda::core::row_math
