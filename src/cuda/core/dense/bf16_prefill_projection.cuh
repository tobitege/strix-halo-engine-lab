#pragma once

#include "core/bf16_prefill_projection.hpp"
#include "strix/cuda_core/dense_prefill.hpp"

namespace strix::cuda_core {

// Load owns the prepared image table and runtime owns one activation
// workspace per stream. Each ordered call starts a new producer epoch.
struct Bf16E4m3Prefill {
    const lowprec::Resolution<lowprec::GemmQContract>& route;
    std::span<const core::PreparedBf16Projection<DenseE4m3Image>> weights;
    DenseE4m3Image activation;
    unsigned min_rows, max_rows, max_input_width;
};

template <class Bf16>
cudaError_t enqueue_bf16_prefill_projection(const Bf16E4m3Prefill* plan, const float* input,
    unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> views, cudaStream_t stream,
    Bf16&& exact) {
    if (!plan || rows < plan->min_rows || rows > plan->max_rows || width > plan->max_input_width ||
        views.size() > core::rows::kMaxJobs || !core::dense_prefill::is_row_e4m3(plan->route) ||
        plan->route.identity() != core::dense_prefill::kRowE4m3F32) return exact(views);
    std::array<core::Bf16RowProjection, core::rows::kMaxJobs> bf16{};
    std::array<DenseE4m3Projection, core::rows::kMaxJobs> packed{};
    std::size_t bf16_count = 0, packed_count = 0;
    const auto& a = plan->activation;
    for (const auto& projection : views) {
        const auto weight = std::ranges::find_if(plan->weights,
            [&](const auto& w) { return w.matches(projection, width); });
        if (weight == plan->weights.end()) {
            bf16[bf16_count++] = projection;
            continue;
        }
        packed[packed_count++] = {
            {a.view(), weight->image.view(), {projection.output, std::size_t{projection.outputs} * sizeof(float)},
             rows, projection.outputs, width},
            a.failure, weight->image.failure};
    }
    if (!packed_count) return exact(views);
    const auto status = dense_big_pack_e4m3_rows(input, std::size_t{width} * sizeof(float), lowprec::Format::fp32,
                                                 rows, width, a, stream);
    if (status == cudaErrorNotSupported) return exact(views);
    if (status != cudaSuccess) return status;
    if (const auto submitted = dense_big_e4m3_rows(plan->route, std::span(packed).first(packed_count), stream);
        submitted != cudaSuccess) return submitted;
    return bf16_count ? exact(std::span(bf16).first(bf16_count)) : cudaSuccess;
}

}  // namespace strix::cuda_core
