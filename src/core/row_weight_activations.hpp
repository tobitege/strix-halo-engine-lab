#pragma once

#include "strix/device/runtime.hpp"
#include "strix/lowprec/tensor_projection.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/common.cuh"
#include <cuda_fp8.h>
#endif

#include <cmath>
#include <limits>

namespace strix::lowprec::row_weight_activations {

namespace gpu = device::native;
inline constexpr unsigned kThreads = 128U;

struct Rows {
    std::uint8_t* codes{};
    float* scales{};
};

// Dynamic per-input-row quantization from the incoming FP32 activation.
// Nonfinite input poisons its score row. An all-zero row uses unit scale.
template <TensorActivation Format>
__global__ void quantize(const float* input, unsigned width, Rows output) {
    constexpr float max_code = Format == TensorActivation::int8_row ? 127.0F : 448.0F;
    const auto row = blockIdx.x;
    const auto tid = threadIdx.x;
#if !defined(__HIPCC__)
    cuda_core::pdl_trigger();
    cuda_core::pdl_wait();
#endif
    const auto offset = std::size_t{row} * width;
    float peak = 0.0F;
    for (std::size_t k = tid; k < width; k += kThreads) {
        const float x = input[offset + k];
        peak = fmaxf(peak, isfinite(x) ? fabsf(x) : std::numeric_limits<float>::infinity());
    }
    __shared__ float maxima[kThreads];
    maxima[tid] = peak;
    __syncthreads();
    for (unsigned stride = kThreads / 2U; stride != 0U; stride /= 2U) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    peak = maxima[0];
    const bool finite = isfinite(peak);
    const float scale = peak == 0.0F ? 1.0F :
        fmaxf(peak / max_code, std::numeric_limits<float>::min());
    if (tid == 0U)
        output.scales[row] = finite ? scale : std::numeric_limits<float>::quiet_NaN();

    const float inv = finite ? 1.0F / scale : 0.0F;
    for (std::size_t k = tid; k < width; k += kThreads) {
        const float x = finite ? input[offset + k] * inv : 0.0F;
        if constexpr (Format == TensorActivation::int8_row) {
            const int code = __float2int_rn(fminf(max_code, fmaxf(-max_code, x)));
            output.codes[offset + k] = static_cast<std::uint8_t>(code);
#if !defined(__HIPCC__)
        } else {
            output.codes[offset + k] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#endif
        }
    }
}

[[nodiscard]] inline gpu::Status enqueue(TensorActivation format, const float* input,
    unsigned rows, unsigned width, Rows output, gpu::Stream stream) {
#if defined(__HIPCC__)
    if (format != TensorActivation::int8_row) return hipErrorNotSupported;
    hipLaunchKernelGGL((quantize<TensorActivation::int8_row>), dim3(rows), dim3(kThreads), 0U, stream,
                       input, width, output);
    return hipGetLastError();
#else
    if (format == TensorActivation::int8_row)
        return cuda_core::launch_pdl(quantize<TensorActivation::int8_row>, dim3(rows), dim3(kThreads), stream,
                                     input, width, output);
    if (format == TensorActivation::e4m3_row)
        return cuda_core::launch_pdl(quantize<TensorActivation::e4m3_row>, dim3(rows), dim3(kThreads), stream,
                                     input, width, output);
    return cudaErrorNotSupported;
#endif
}

} // namespace strix::lowprec::row_weight_activations
