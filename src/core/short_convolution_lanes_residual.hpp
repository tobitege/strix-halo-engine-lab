#pragma once

// Lane post convolution with the residual add in its epilogue, for every backend (HIP and CUDA compile the same body):
// the shared lane rows body core::causal_conv::detail::convolve_lane_rows with an add tail. Each lane (or the head lane of
// a taped window) owns both operations on the same element, so the tail reads back the value its own thread stored.
// The add functors are those of the separate residual add leaf (residual_mix::launch_add: pointwise::Add and
// residual_mix::detail::AddRound), so the stored sum holds that leaf's bits.
#include "core/residual_mix.hpp"
#include "core/short_convolution.hpp"
#include "strix/exec/route_counters.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace strix::core::causal_conv {
namespace detail {

template <bool RoundConv, class Ops, class History, class Add>
__global__ void convolve_lanes_add_kernel(ShortConvolution plan, LaneArgs<History> args, Add add) {
    convolve_lane_rows<false, RoundConv, false, Ops>(plan, args, 0U, add);
}

}  // namespace detail

// Host-side contract of launch_lanes_with_residual (no device needed): static taps; exactly one add operand is the
// convolution output; the add spans every lane row of the plan's channels; the input is not the sum.
template <class History>
[[nodiscard]] inline bool lanes_residual_admits(const ShortConvolution& plan, const LaneArgs<History>& args,
                                                const residual_mix::AddArgs& add) {
    return valid_lanes(plan, args) && plan.dynamic_groups == 0U && add.lhs && add.rhs && add.output &&
           (add.lhs == args.output) != (add.rhs == args.output) && add.elements % args.lanes == 0U &&
           add.elements / args.lanes == plan.channels && args.input != add.output;
}

// Each lane (or the head of a taped window) owns both operations on the
// same element. Padding still writes its transient rows, as in the split
// chain. Input, weights, history and tape are disjoint from residual and
// sum. The two add operands are disjoint. Sum may exactly alias either.
template <bool RoundConv, class Ops = IncumbentOps, class History>
pointwise::Status launch_lanes_with_residual(const ShortConvolution& plan, const LaneArgs<History>& args,
                                             residual_mix::AddArgs add, pointwise::Stream stream) {
    if (!lanes_residual_admits(plan, args, add)) return pointwise::invalid;
    const Args shape{args.lanes, args.input, args.static_weights, nullptr, nullptr, args.output};
    const auto grid = lanes_grid(launch_plan(plan, shape).channel_blocks, args.lanes);
    if (add.round_bf16) {
        const residual_mix::detail::AddRound tail{add.lhs, add.rhs, add.output};
        detail::convolve_lanes_add_kernel<RoundConv, Ops><<<grid, LaunchPlan::threads, 0, stream>>>(plan, args, tail);
    } else {
        const pointwise::Add tail{add.lhs, add.rhs, add.output};
        detail::convolve_lanes_add_kernel<RoundConv, Ops><<<grid, LaunchPlan::threads, 0, stream>>>(plan, args, tail);
    }
    const auto status = pointwise::last_error();
    if (status == pointwise::Status{}) exec::record_fusion_site(exec::FusionSite::lane_conv_add);
    return status;
}

}  // namespace strix::core::causal_conv
#endif
