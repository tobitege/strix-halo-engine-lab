#pragma once

#include "attn_core/q4_kv_prelude.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strix::attn_core::q4_kv {

enum class Prelude { fused, separate };

namespace detail {

enum class Stage { fused, normalize, rotate, pack };

__device__ __forceinline__ float exchange(float value, unsigned distance) {
#if defined(__HIPCC__)
    return __shfl_xor(value, static_cast<int>(distance), 32);
#else
    return __shfl_xor_sync(0xffffffffU, value, static_cast<int>(distance));
#endif
}

template <unsigned Width>
__device__ float norm_rope(const Args& args, const Plane& plane, float value, unsigned feature,
                           std::uint64_t position, float* scratch) {
    if (plane.rms_weight) {
        scratch[feature] = value * value;
        __syncthreads();
        for (unsigned stride = Width / 2U; stride != 0U; stride /= 2U) {
            if (feature < stride) scratch[feature] += scratch[feature + stride];
            __syncthreads();
        }
        const float inverse = 1.0F / sqrtf(scratch[0] / static_cast<float>(Width) + args.epsilon);
        value = (value * inverse) * plane.rms_weight[feature];
        __syncthreads();
    }
    if (!plane.rope) return value;
    scratch[feature] = value;
    __syncthreads();
    if (feature >= args.rotary_width) return value;
    const unsigned half = args.rotary_width / 2U;
    const auto* cs = args.cosine_sine + position * args.rotary_width + 2U * (feature % half);
    const float peer = feature < half ? -scratch[feature + half] : scratch[feature - half];
    return fmaf(peer, cs[1], value * cs[0]);
}

template <unsigned Width>
__device__ float hadamard(float value, unsigned feature, float* scratch) {
    // Same ascending-stride butterflies as the shared host reference.
    // Intra-wave exchanges stay in registers.
#pragma unroll
    for (unsigned distance = 1U; distance < 32U; distance *= 2U) {
        const float peer = exchange(value, distance);
        value = feature & distance ? peer - value : value + peer;
    }
#pragma unroll
    for (unsigned distance = 32U; distance < Width; distance *= 2U) {
        __syncthreads();
        scratch[feature] = value;
        __syncthreads();
        const float peer = scratch[feature ^ distance];
        value = feature & distance ? peer - value : value + peer;
    }
    return value * (1.0F / sqrtf(static_cast<float>(Width)));
}

__device__ void pack(Block& output, float value, unsigned lane, unsigned* failure) {
    const float invalid = weight::scalar_float::u2f(0x7f800000U);
    float peak = finite(value) ? value : invalid;
#pragma unroll
    for (unsigned distance = 16U; distance != 0U; distance /= 2U)
        peak = signed_peak(peak, exchange(peak, distance));
    const auto scale = numeric::f16_bits::f32_to_f16_bits(peak / -8.0F);
    if ((scale & 0x7c00U) == 0x7c00U) {
        if (lane == 0U) atomicOr(failure, 1U);
        return;
    }
    const auto q = code(value, peak);
    const auto high = exchange(static_cast<float>(q), group / 2U);
    if (lane == 0U) output.scale = scale;
    if (lane < group / 2U) output.codes[lane] = static_cast<std::uint8_t>(q | (static_cast<unsigned>(high) << 4U));
}

template <unsigned Width, Stage Step>
__global__ void prelude(Args args) {
    const Plane& plane = args.plane[blockIdx.z];
    if (blockIdx.y >= plane.heads) return;
    const unsigned feature = threadIdx.x;
    const auto offset = (std::size_t{blockIdx.x} * plane.heads + blockIdx.y) * Width;
    __shared__ float scratch[Width];
    const std::uint64_t position = args.positions ? args.positions[blockIdx.x]
                                                 : args.first_position + blockIdx.x;
    if (plane.rope && position >= args.rope_rows) {
        if constexpr (Step == Stage::normalize || Step == Stage::fused)
            if (feature == 0U) atomicOr(args.failure, 1U);
        return;
    }
    float value;
    if constexpr (Step == Stage::normalize || Step == Stage::fused) {
        value = norm_rope<Width>(args, plane,
            plane.input[std::size_t{blockIdx.x} * plane.row_stride + blockIdx.y * Width + feature],
            feature, position, scratch);
    } else {
        value = plane.transformed[offset + feature];
    }
    if constexpr (Step == Stage::rotate || Step == Stage::fused)
        value = hadamard<Width>(value, feature, scratch);
    if constexpr (Step != Stage::pack)
        if (plane.transformed) plane.transformed[offset + feature] = value;
    if constexpr (Step == Stage::pack || Step == Stage::fused) {
        if (plane.packed) pack(plane.packed[(offset + feature) / group], value, feature % group, args.failure);
        else if (!finite(value)) atomicOr(args.failure, 1U);
    }
}

#if defined(__HIPCC__)
using Error = hipError_t;
using Stream = hipStream_t;
inline constexpr Error success = hipSuccess, invalid = hipErrorInvalidValue;
inline Error last_error() { return hipGetLastError(); }
#else
using Error = cudaError_t;
using Stream = cudaStream_t;
inline constexpr Error success = cudaSuccess, invalid = cudaErrorInvalidValue;
inline Error last_error() { return cudaGetLastError(); }
#endif

template <unsigned Width>
Error enqueue(const Args& args, Prelude mode, dim3 grid, Stream stream) {
    if (mode == Prelude::fused) {
        prelude<Width, Stage::fused><<<grid, Width, 0, stream>>>(args);
    } else {
        prelude<Width, Stage::normalize><<<grid, Width, 0, stream>>>(args);
        if (auto e = last_error(); e != success) return e;
        prelude<Width, Stage::rotate><<<grid, Width, 0, stream>>>(args);
        if (auto e = last_error(); e != success) return e;
        prelude<Width, Stage::pack><<<grid, Width, 0, stream>>>(args);
    }
    return last_error();
}

} // namespace detail

// Each plane owns its writable rows. Exact in-place input/output is permitted
// with a dense input stride. Planes, weights and RoPE tables otherwise cannot
// overlap writable storage. Use the backend's strict FP32 compilation flags.
inline detail::Error enqueue(const Args& args, Prelude mode, detail::Stream stream) {
    if (!valid(args, mode == Prelude::separate)) return detail::invalid;
    unsigned heads = 0;
    for (const auto& plane : args.plane) if (plane.heads > heads) heads = plane.heads;
    const dim3 grid(args.rows, heads, planes);
    switch (args.width) {
        case 64U: return detail::enqueue<64U>(args, mode, grid, stream);
        case 128U: return detail::enqueue<128U>(args, mode, grid, stream);
        case 256U: return detail::enqueue<256U>(args, mode, grid, stream);
        default: return detail::enqueue<512U>(args, mode, grid, stream);
    }
}

}  // namespace strix::attn_core::q4_kv
