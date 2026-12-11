#pragma once

#include "cuda/core/dense/row_dot.cuh"
#include "cuda/core/resident_tail.cuh"
#include "moe_core/route_wave_kernel.hpp"
#include "strix/device/decode_geometry.hpp"

#include <cuda/atomic>

namespace strix::cuda_core {

struct Bf16RouteProjection {
    const std::uint16_t* weight;
    const float* input;
    unsigned hidden;
    float* logits;
    unsigned* arrivals;  // Zero on entry. Exclusively owned by this serial router chain.
};

template <class Policy>
[[nodiscard]] constexpr device::LaunchGeometry route_topk_launch() {
    return device::decode_geometry::dense_fma(Policy::value.experts);
}

namespace detail {

// Every warp runs the incumbent dense FP32 dot for one expert. The last CTA
// runs the checked selector on the resulting FP32 rows. There is no polling
// or requirement that the grid fit concurrently on the device.
template <class Policy, class Math, class Traits>
__global__ void bf16_route_topk(Bf16RouteProjection projection, const float* bias,
                                unsigned* ids, float* weights, unsigned* failure, bool overlap) {
    constexpr unsigned warps = device::decode_geometry::dense_warps;
    constexpr unsigned experts = Policy::value.experts;
    const unsigned expert = blockIdx.x * warps + threadIdx.x / 32U;
    const unsigned lane = threadIdx.x % 32U;

    if (overlap && expert < experts)
        row_dot::prefetch_row<WeightFormat::bf16>(projection.weight, expert, projection.hidden, static_cast<int>(lane));
    resident_tail::enter_if(overlap);

    if (expert < experts) {
        float acc[1][1]{{0.0F}};
        row_dot::dot_bf16<1, 1>(projection.weight + std::size_t{expert} * projection.hidden,
            projection.hidden, projection.input, projection.hidden, 1U, static_cast<int>(lane), acc);
        const float logit = warp_sum_xor(acc[0][0]);
        if (lane == 0U) projection.logits[expert] = logit;
    }

    // The block barrier collects the warp stores. Each acq_rel arrival
    // acquires earlier CTAs' publications and releases them to the next CTA.
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0U) {
        ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> count(*projection.arrivals);
        last = count.fetch_add(1U, ::cuda::memory_order_acq_rel) + 1U == gridDim.x;
        if (last) count.store(0U, ::cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (last && threadIdx.x < 32U) {
        struct SingleRow {
            __device__ unsigned row(unsigned) const { return 0U; }
            enum : unsigned { kWaves = 1U };
        };
        moe_core::route_wave_body<Policy::value, Math, Traits, SingleRow>(
            projection.logits, bias, ids, weights, failure, 1U);
    }
}

}  // namespace detail

template <class Policy, class Math, class Traits>
cudaError_t enqueue_route_topk(const Bf16RouteProjection& projection, const float* bias,
                               unsigned* ids, float* weights, unsigned* failure, cudaStream_t stream) {
    static_assert(moe::validate(Policy::value) == nullptr && Traits::checked_status);
    constexpr auto shape = route_topk_launch<Policy>();
    return resident_tail::launch_step(detail::bf16_route_topk<Policy, Math, Traits>,
        shape.template grid<dim3>(), shape.template block<dim3>(), 0, stream, projection, bias, ids, weights, failure);
}

}  // namespace strix::cuda_core
