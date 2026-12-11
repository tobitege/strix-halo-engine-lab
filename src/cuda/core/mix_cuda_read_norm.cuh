#pragma once

// CUDA body of the add-free row-grid read + norm (core::residual_mix::read_norm_rows_admits / bind_residual_read_norm):
// one launch for the bank readout of a cohort's token rows and the layer-input RMSNorm of each readout query, one
// 256-thread block per row. Every image holds the bits of the leaves it replaces, in the same buffers:
//   readout  the incumbent bank_softmax body (mix_body.inc, serial bank schedule: the paired schedule launch_mix uses for
//            one or two rows splits each bank's 256 virtual lanes into the first level of the same halving tree,
//            mix_cuda.cuh), raw rows stored to mix.output[q];
//   norm     per query q with norm[q].output, the rmsnorm_bf16 leaf (norms/norm_body.inc, Mode::rms_bf16, 256 threads):
//            thread t adds __fmul_rn(x, x) of x[t + 256 i] with __fadd_rn in ascending i from 0 (padding terms add +0, so
//            the register count does not change the sum), block_sum256 (warp xor butterfly, the 8 warp sums in order),
//            STRIX_CUDA_RMS_INVERSE_RN, y = bf16_rn(__fmul_rn(__fmul_rn(x, inv), gain)) widened to FP32.
// The norm reads the raw row this block stored (after the body's final __syncthreads), never another block's row, so a
// row's bits do not depend on the row count or its place in the grid.
#include "mix_cuda.cuh"
#include "common.cuh"
#include "norms/row_math.cuh"
#include "strix/exec/route_counters.hpp"

#include <cuda_bf16.h>

#include <optional>

namespace strix::cuda::mix {
namespace detail {

inline constexpr unsigned kReadNormRegs = ::strix::core::residual_mix::kTransitionMaxWidth / kLanes;

template <bool Normalized>
__global__ void __launch_bounds__(kLanes) bank_softmax_rms(const residual::TransitionArgs transition) {
    constexpr bool ParallelBanks = false;
    constexpr bool Masked = false;
    [[maybe_unused]] const core::StepRows<1> binding{};
    const residual::MixArgs& args = transition.mix;
#include "mix_body.inc"
#include "mix_read_norm_epilogue.inc"
}

}  // namespace detail

// One launch for args.mix.rows rows (grid = rows, 256 threads). Refuses (cudaErrorInvalidValue, nothing enqueued) what
// read_norm_rows_admits declines.
[[nodiscard]] inline cudaError_t enqueue_read_norm(const ::strix::core::residual_mix::TransitionArgs& args,
                                                   cudaStream_t stream) {
    constexpr auto max_width = std::numeric_limits<unsigned>::max() - detail::kMaxOutputStride + 1U;
    if (!::strix::core::residual_mix::read_norm_rows_admits(args) || args.mix.rows > detail::kGridLimit ||
        args.mix.width > max_width) return cudaErrorInvalidValue;
    if (args.mix.normalized) detail::bank_softmax_rms<true><<<args.mix.rows, detail::kLanes, 0, stream>>>(args);
    else detail::bank_softmax_rms<false><<<args.mix.rows, detail::kLanes, 0, stream>>>(args);
    return cudaGetLastError();
}

}  // namespace strix::cuda::mix

namespace strix::core::residual_mix {

// CUDA twin of the HIP try_launch_residual_read_norm (core/residual_transition_hip.hpp): same signature, so an engine
// binds one call on both backends. nullopt: the shapes do not bind or admit (the caller runs the separate leaves).
inline std::optional<cudaError_t> try_launch_residual_read_norm(
    std::span<const ConstRows> previous, ConstRows current, ConstRows queries, std::span<const MutableRows> raw,
    std::span<const MutableRows> normalized, std::span<const std::uint16_t* const> gains, unsigned width,
    float read_epsilon, float norm_epsilon, cudaStream_t stream, unsigned max_rows = 1U) {
    TransitionArgs args{};
    if (!bind_residual_read_norm(args, previous, current, queries, raw, normalized, gains, width, read_epsilon,
                                 norm_epsilon, std::min(max_rows, kTransitionMaxRows)) ||
        !read_norm_rows_admits(args))
        return std::nullopt;
    const auto status = ::strix::cuda::mix::enqueue_read_norm(args, stream);
    if (status == cudaSuccess) {
        exec::record_fusion_site(exec::FusionSite::read_norm);
        exec::record_fusion_site(exec::FusionSite::read_norm_queries, raw.size());
    }
    return status;
}

}  // namespace strix::core::residual_mix
