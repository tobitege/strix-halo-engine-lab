#pragma once

#include "core/integer_projection_device.hpp"
#include "moe_core/grouped_dispatch.hpp"

namespace strix::moe_core::grouped_integer_projection {

namespace ip = core::integer_projection;
namespace lp = lowprec;

struct LayerImages {
    ip::Image gate_up, down;
};

template <weight::microscaled::MatrixFormat Format>
struct ExpertRows {
    const device_grouped::ExpertWeights* experts;
    unsigned columns_per_expert;
    bool gate_up;

    __device__ float get(unsigned row, unsigned column) const {
        const auto& expert = experts[row / columns_per_expert];
        const ip::MicroscaledRows<Format> source{{gate_up ? expert.gate_up : expert.down}};
        return source.get(row % columns_per_expert, column);
    }
};

namespace detail {

struct GatheredInput {
    const float* input;
    const unsigned* source_rows;
    unsigned width;

    __device__ float get(unsigned row, unsigned column) const {
        return weight::scalar_float::bf16_round(input[std::size_t{source_rows[row]} * width + column]);
    }
};

struct Batch {
    ip::Image activation, weights;
    grouped_microscaled::Args projection;
    const unsigned* experts;
    const unsigned* begins;
    lp::GemmQContract contract;

    __device__ lp::GemmQArgs args(unsigned index) const {
        if ((projection.failure && *projection.failure) || index >= *projection.tile_count) return {};
        const auto rows = projection.tiles[index];
        return {activation.rows(begins[index]), weights.rows(std::size_t{experts[index]} * projection.outputs),
                {rows.output, rows.output_row * sizeof(float)}, rows.rows, projection.outputs, projection.inputs};
    }

#if defined(__HIPCC__)
    __device__ lp::hip_backend::gemm_detail::IntegerArgs at(unsigned index) const {
        const auto view = args(index);
        return {{{contract.a, view.a}}, {{contract.b, view.b}},
                {static_cast<std::uint8_t*>(view.output.data), view.output.row_stride_bytes, projection.outputs,
                 lp::Format::fp32},
                static_cast<unsigned>(view.m), projection.outputs, projection.inputs, ip::kGroup, ip::kGroup};
    }
#else
    __device__ lp::GemmQArgs at(unsigned index) const { return args(index); }
#endif
};

#if defined(__HIPCC__)
template <int Bits>
ip::Status project_batch(const Batch& batch, ip::gpu::Stream stream) {
    namespace wmma = lp::hip_backend::rdna_wmma;
    const auto& p = batch.projection;
    if (p.max_tile_rows <= wmma::Decode::rows)
        return wmma::launch_grouped<Bits, wmma::Decode>(batch, p.count, p.max_tile_rows, p.outputs, stream);
    return wmma::launch_grouped<Bits, wmma::Prefill>(batch, p.count, p.max_tile_rows, p.outputs, stream);
}
#else
template <lp::Format A, lp::Format B>
ip::Status project_batch(const Batch& batch, ip::gpu::Stream stream) {
    namespace mma = cuda::core::lowprec::detail;
    const auto& p = batch.projection;
    constexpr auto columns = mma::kTileN * mma::kWarpsPerBlock;
    const dim3 grid(1U + (p.outputs - 1U) / columns, 1U + (p.max_tile_rows - 1U) / mma::kTileM, p.count);
    mma::gemm_grouped<mma::Int8Tile<false, A, B>><<<grid, mma::kWarpsPerBlock * mma::kWarpSize, 0U, stream>>>(
        batch, batch.contract);
    return cudaGetLastError();
}
#endif

inline ip::Status project(const lp::Resolution<lp::GemmQContract>& route, const Batch& batch, ip::gpu::Stream stream) {
#if defined(__HIPCC__)
    return route.candidate.matrix == lp::MatrixClass::iu4 ? project_batch<4>(batch, stream) : project_batch<8>(batch, stream);
#else
    using enum lp::Format;
    const auto& contract = route.candidate.contract;
    if (contract.a.format == int4) return project_batch<int4, int4>(batch, stream);
    if (contract.b.format == int4) return project_batch<int8, int4>(batch, stream);
    return project_batch<int8, int8>(batch, stream);
#endif
}

}  // namespace detail

// Reuse the resident grouped plan, expert activation and combine. Only the
// input preparation and the operand views of the two GEMMs change.
template <class Config>
struct Override {
    lp::Resolution<lp::GemmQContract> route;
    LayerImages weights;
    ip::Image scratch;

    explicit operator bool() const { return route.body == lp::Body::native; }

    ip::Status operator()(const grouped_dispatch::DevicePlan& plan, const grouped_dispatch::detail::Visit& visit,
                          std::span<const float> input, std::span<float> output,
                          grouped_dispatch::Workspace work, device_grouped::CsrTables csr, ip::gpu::Stream stream) const {
        const auto gate_image = scratch;
        auto down_image = scratch;
        down_image.columns = Config::intermediate;
        auto status = ip::prepare(
            detail::GatheredInput{input.data(), plan.assignment_rows.data(), Config::hidden},
            gate_image, visit.assignments, stream, plan.failure);
        if (status != ip::success) return status;
        status = detail::project(route, {gate_image, weights.gate_up, visit.gate_up, csr.experts, csr.begins,
                                         route.candidate.contract}, stream);
        if (status != ip::success) return status;
        status = Config::Activation::launch(
            {work.fp32.data(), work.bf16.data(), visit.assignments, Config::intermediate,
             2U * Config::intermediate, Config::intermediate, plan.failure}, stream);
        if (status != ip::success) return status;
        status = ip::prepare(ip::Bf16Rows{work.bf16.data(), Config::intermediate},
                             down_image, visit.assignments, stream, plan.failure);
        if (status != ip::success) return status;
        status = detail::project(route, {down_image, weights.down, visit.down, csr.experts, csr.begins,
                                         route.candidate.contract}, stream);
        if (status != ip::success) return status;
        return Config::Combine::launch(
            {work.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
             plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream);
    }
};

}  // namespace strix::moe_core::grouped_integer_projection
