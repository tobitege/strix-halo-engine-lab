#pragma once

#include "common.cuh"
#include "norms/row_math.cuh"
#include "ops/norm/norm_device.hpp"
#include "prepared_kv_write.hpp"

namespace strix::cuda_core {
namespace {

template <bool Dynamic, class Ops>
__global__ void prepared_kv_convolution_kernel(const PreparedKvConvolution args) {
    namespace conv = core::causal_conv;
    namespace norm = ops::norm;
    constexpr unsigned width = kPreparedKvHeadWidth;
    const unsigned lane = threadIdx.x;
    const unsigned head = blockIdx.x;
    const unsigned position = args.device_position ? *args.device_position : args.position;
    if (!attn_core::prepared_kv_position_valid(args.destination, position)) return;

    const bool key = blockIdx.y == 0U;
    const auto& operand = key ? args.keys : args.values;
    const conv::Args rows{1U, operand.input, operand.static_weights, operand.dynamic_weights,
                          operand.history, operand.output};
    const auto channel = std::size_t{head} * width + lane;
    const auto slot = attn_core::prepared_kv_offset(args.destination, args.heads * width, position);
    if (lane < width) {
        if (key) conv::detail::convolve_channel<Dynamic, true, false, true, Ops>(
            args.plan, rows, width, channel, 0U, 1U);
        else conv::detail::convolve_channel<Dynamic, true, true, true, Ops>(
            args.plan, rows, width, channel, 0U, 1U);
    }
    if (key) {
        __shared__ float squares[width];
        const norm::Bf16HeadClipArgs clip{rows.output, nullptr, rows.output, 1U, args.heads, width,
                                        args.epsilon, args.key_clip, {}};
        norm::clip_head_lanes<width>(clip, head, 0U, squares, lane);
        if (lane < width)
            args.destination.keys[slot + channel] = __bfloat16_as_ushort(__float2bfloat16_rn(rows.output[channel]));
    } else {
        // The incumbent CUDA BF16 RMS has one value per lane for d=128
        // and reduces with all 256 threads, including its zero padding.
        __shared__ float warp_squares[8];
        const float input = lane < width ? rows.output[channel] : 0.0F;
        const float value = cuda::core::row_math::rms_bf16_head128(input, args.epsilon, warp_squares);
        if (lane < width) {
            rows.output[channel] = value;
            args.destination.values[slot + channel] = __bfloat16_as_ushort(__float2bfloat16_rn(rows.output[channel]));
        }
    }
}

}  // namespace

cudaError_t enqueue_prepared_kv_convolution(const PreparedKvConvolution& a, cudaStream_t stream) {
    if (!prepared_kv_convolution_admits(a)) return cudaErrorInvalidValue;
    const auto geometry = prepared_kv_convolution_geometry(a.heads);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    const auto launch = [&]<class Ops>() {
        if (a.plan.dynamic_groups != 0U) prepared_kv_convolution_kernel<true, Ops><<<grid, block, 0, stream>>>(a);
        else prepared_kv_convolution_kernel<false, Ops><<<grid, block, 0, stream>>>(a);
    };
    if (a.ordered_operands) launch.template operator()<core::causal_conv::OrderedOps>();
    else launch.template operator()<core::causal_conv::IncumbentOps>();
    return cudaGetLastError();
}

}  // namespace strix::cuda_core
