#pragma once
// Launch of the prepared-GQA lane post convolution with the decode residual add in its epilogue, for every backend: the
// shared core body core::causal_conv::launch_lanes_with_residual with the prepared-GQA plan and ordered operations (the
// split chain's order: the lane convolution leaf enqueue_prepared_gqa_post_convolution_lanes, then the add leaf).
// Engines bind it.
#include "prepared_gqa.hpp"
#include "core/residual_mix_plan.hpp"
#include "core/short_convolution_lanes_residual.hpp"
#include "strix/state/lane_view.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace strix::attn_core {
template <class Shape>
core::pointwise::Status launch_prepared_gqa_post_convolution_lanes_add(
    unsigned lanes, const float* weights, const float* input, state::LaneState<float> history, float* output,
    core::residual_mix::AddArgs add, core::pointwise::Stream stream) {
    if (lanes == 0 || lanes > 65535U || !weights || !input || !output || input == output) return core::pointwise::invalid;
    constexpr core::ShortConvolution plan = prepared_gqa_post_convolution_plan<Shape>();
    return core::causal_conv::launch_lanes_with_residual<kPreparedGqaPostConvolutionRound,
                                                         core::causal_conv::OrderedOps>(
        plan, core::causal_conv::LaneArgs{lanes, input, weights, nullptr, history, output}, add, stream);
}
}  // namespace strix::attn_core
#endif
