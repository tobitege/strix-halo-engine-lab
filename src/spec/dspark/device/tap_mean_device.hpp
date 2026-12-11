#pragma once
// DSpark target taps on the device (every engine whose drafter reads post-layer stream means): for each row of a target
// window, a = BF16(sum of the S streams in stream order in FP32 / S), written into the drafter's tap slot of that row's
// position. The CPU contract is strix::spec::dspark::tap_mean_bf16 (same order, same rounding); the taps never reach the
// host and the launch needs no fence (it is ordered on the target's stream before the drafter's projection).
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace strix::dspark::taps {
namespace detail {

template <unsigned Streams>
__global__ void stream_mean_bf16_kernel(const float* __restrict__ streams, unsigned rows, unsigned hidden,
                                        float* __restrict__ out, std::size_t out_stride) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= std::size_t{rows} * hidden) return;
    const std::size_t row = i / hidden, col = i % hidden;
    const float* in = streams + row * Streams * hidden + col;
    float sum = in[0];
#pragma unroll
    for (unsigned s = 1; s < Streams; ++s) sum += in[std::size_t{s} * hidden];
    out[row * out_stride + col] = ::strix::weight::scalar_float::bf16_round(sum / static_cast<float>(Streams));
}

}  // namespace detail

// streams [rows][Streams][hidden] (device) -> out[row * out_stride + c] (device), c < hidden. Compile with
// -ffp-contract=off (no FMA in a sum); the division by a power of two is exact.
template <unsigned Streams>
inline hipError_t enqueue_stream_mean_bf16(const float* streams, unsigned rows, unsigned hidden, float* out,
                                           std::size_t out_stride, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    constexpr unsigned kThreads = 256U;
    const std::size_t n = std::size_t{rows} * hidden;
    detail::stream_mean_bf16_kernel<Streams><<<static_cast<unsigned>((n + kThreads - 1U) / kThreads), kThreads, 0, stream>>>(
        streams, rows, hidden, out, out_stride);
    return hipGetLastError();
}

}  // namespace strix::dspark::taps
