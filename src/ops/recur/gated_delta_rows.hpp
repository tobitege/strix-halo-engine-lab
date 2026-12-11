#pragma once
// F9 `recur` HIP home: the gated delta step over the rows of one window in one launch (gated_delta_policy.hpp has the
// formula and the policies; gated_delta_step.hpp the single-row form). The retained state tile stays in registers from row
// to row; row r runs exactly the operations of the single-row step on the qkv / beta / gate / core of row r, in the same
// order, so the bits equal `rows` separate launches. `state` is loaded once before any store and the final tile goes to
// `state_out` (== state for in place). The reduction buffer's physical index is the form F (gdn_recurrent_lds_index.hpp:
// same elements, pairs and order for every form). gated_delta_rows_body.inc is the former recurrent_rows_kernel body.
#include <hip/hip_runtime.h>

#include "attn_core/recurrent_round.hpp"
#include "ops/recur/gated_delta_policy.hpp"
#include "strix/gdn_recurrent_lds_index.hpp"

#include <cstdint>

namespace strix::ops::recur {

namespace gdn_recurrent_lds = ::strix::gdn_recurrent_lds;

// Launch: grid value_heads * (head_dim / kStepValueTile), block kStepThreads, head_dim == kStepThreads.
template <gdn_recurrent_lds::Form F, class Policy>
__global__ __launch_bounds__(kStepThreads) void gated_delta_rows_kernel(
    const float* qkv, const float* beta, const float* gate, const float* state, float* state_out, float* core,
    std::uint32_t key_heads, std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t rows,
    std::uint64_t qkv_stride, std::uint64_t core_stride, Policy policy) {
#include "ops/recur/gated_delta_rows_body.inc"
}

// Grid.y selects one group. Each group walks its consecutive rows on its own state, using the window arithmetic.
template <gdn_recurrent_lds::Form F, class Groups, class Policy>
__global__ __launch_bounds__(kStepThreads) void gated_delta_slot_rows_kernel(
    const float* qkv_all, const float* beta_all, const float* gate_all, float* core_all, Groups groups,
    std::uint32_t key_heads, std::uint32_t value_heads, std::uint32_t head_dim,
    std::uint64_t qkv_stride, std::uint64_t core_stride, Policy policy) {
    const auto& group = groups.group[blockIdx.y];
    const auto first = static_cast<std::uint64_t>(group.row0);
    const float* qkv = qkv_all + first * qkv_stride;
    const float* beta = beta_all + first * value_heads;
    const float* gate = gate_all + first * policy.gate_row_stride(value_heads, head_dim);
    float* core = core_all + first * core_stride;
    const float* state = group.matrix;
    float* state_out = group.matrix_out ? group.matrix_out : const_cast<float*>(group.matrix);
    const std::uint32_t rows = group.rows;
#include "ops/recur/gated_delta_rows_body.inc"
}

// Publish the kept convolution history and the matching recurrent image. The replay
// arm runs the same row body with the caller's state-only recurrence policy.
template <gdn_recurrent_lds::Form F, bool Tape, class View, class ReplayPolicy>
__global__ __launch_bounds__(kStepThreads)
void gated_delta_commit_partial_kernel(View v, std::uint32_t recur_blocks) {
    const auto layer = static_cast<std::size_t>(blockIdx.y);
    const auto head_dim = v.head_dim;
    const auto key_heads = v.key_heads;
    const auto value_heads = v.value_heads;
    const auto rows = v.keep;
    const std::uint64_t qkv_stride = (std::uint64_t{key_heads} * 2U + value_heads) * head_dim;
    if (blockIdx.x >= recur_blocks) {
        const auto channel = (blockIdx.x - recur_blocks) * blockDim.x + threadIdx.x;
        if (channel < qkv_stride)
            attn_core::commit_conv_channel(v.conv + layer * v.conv_layer_stride,
                v.samples + layer * v.sample_layer_stride, v.conv_out + layer * v.conv_layer_stride,
                static_cast<std::uint32_t>(qkv_stride), v.taps, channel, rows);
        return;
    }
    auto* state_out = v.matrix_out + layer * v.matrix_layer_stride;
    if constexpr (Tape) {
        const auto* checkpoint = v.checkpoint + layer * v.checkpoint_layer_stride;
        const auto index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
        const auto elements = std::size_t{value_heads} * head_dim * head_dim;
        const auto stride = std::size_t{recur_blocks} * blockDim.x;
        for (auto i = index; i < elements; i += stride) state_out[i] = checkpoint[i];
    } else {
        const auto* state = v.matrix + layer * v.matrix_layer_stride;
        const auto* qkv = v.qkv + layer * v.qkv_layer_stride;
        const auto* beta = v.beta + layer * v.scalar_layer_stride;
        const auto* gate = v.gate + layer * v.scalar_layer_stride;
        [[maybe_unused]] float* core = nullptr;
        [[maybe_unused]] constexpr std::uint64_t core_stride = 0;
        const ReplayPolicy policy{};
#include "ops/recur/gated_delta_rows_body.inc"
    }
}

}  // namespace strix::ops::recur
