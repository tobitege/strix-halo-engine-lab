#pragma once

#include "cuda/core/common.cuh"
#include "moe_core/device_grouped_plan.hpp"
#include "strix/device/launch_geometry.hpp"

namespace strix::cuda_core {

namespace detail {

__device__ __forceinline__ void expert_prefetch_plane(const std::uint8_t* data, std::size_t bytes, unsigned lines) {
    constexpr std::size_t line_bytes = 128U;
    if (!data) return;
    for (std::size_t line = threadIdx.x; line < lines && line * line_bytes < bytes; line += blockDim.x)
        prefetch_l2(data + line * line_bytes);
}

template <weight::microscaled::MatrixFormat Format>
__device__ __forceinline__ void expert_prefetch_matrix(weight::microscaled::PackedMatrix matrix, unsigned lines) {
    using Operand = weight::microscaled::PackedOperand<Format>;
    expert_prefetch_plane(matrix.codes, matrix.rows * (matrix.columns / Operand::kValuesPerCodeByte), lines);
    expert_prefetch_plane(matrix.block_scales, matrix.rows * (matrix.columns / Operand::kBlockColumns), lines);
}

template <weight::microscaled::MatrixFormat Format>
__global__ void expert_prefetch(const moe_core::device_grouped::ExpertWeights* matrices, const unsigned* predicted_ids,
                                unsigned experts, unsigned lines) {
    const unsigned id = predicted_ids[blockIdx.x];
    if (id >= experts) return;  // Cold start and failed routes have no prediction.
    const auto& weights = matrices[id];
    expert_prefetch_matrix<Format>(weights.gate_up, lines);
    expert_prefetch_matrix<Format>(weights.down, lines);
}

}  // namespace detail

template <weight::microscaled::MatrixFormat Format>
void enqueue_expert_prefetch(const moe_core::device_grouped::ExpertWeights* matrices, const unsigned* predicted_ids,
                             unsigned experts, unsigned lines, device::LaunchGeometry grid, cudaStream_t stream) {
    detail::expert_prefetch<Format><<<grid.grid<dim3>(), grid.block<dim3>(), 0, stream>>>(
        matrices, predicted_ids, experts, lines);
}

}  // namespace strix::cuda_core
