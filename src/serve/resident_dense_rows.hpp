#pragma once

#include "strix/serve/resident_dense_policy.hpp"

#if defined(__HIPCC__)
#include "core/controller_block_plan.hpp"
#include "core/fma_bf16_rows.hpp"

#include <iostream>
#include <stdexcept>

namespace strix::serve {

static_assert(ResidentDensePolicy::tight_verify_rows == core::gemv_rows::max_rows);

// The short controller uses a wave FP32 dot. Its prefill-only image and
// fused gate epilogues bind WMMA, even when the ordinary dense call is tight.
// Packed decode/verify keeps the fused tight controller at every row count, also under the fixed WMMA dense identity
// (ResidentDensePolicy::hip_controller_tiled / hip_controller_fused_rows).
struct ResidentHipControllerRows {
    ResidentDensePolicy policy;
    bool packed_decode;

    [[nodiscard]] bool allow_tiled() const noexcept { return ResidentDensePolicy::hip_controller_tiled(packed_decode); }

    [[nodiscard]] unsigned fused_row_limit() const noexcept {
        return ResidentDensePolicy::hip_controller_fused_rows(packed_decode, core::controller_block::kMaxRows);
    }
};

struct ResidentHipDenseRows {
    ResidentDensePolicy policy;
    unsigned max_outputs;
    bool verify;
    bool tight_groups;
    bool packed_window = false;

    [[nodiscard]] bool preserves_decode_rows(unsigned) const noexcept { return verify; }

    // Every call height under the fixed identity (ResidentDensePolicy::hip_fixed_rows): a height cutoff here made a
    // prompt row's bits follow the chunk the scheduler cut.
    [[nodiscard]] bool binds_fixed_identity(unsigned rows) const noexcept { return policy.hip_fixed_rows(rows); }

    [[nodiscard]] bool admits(const float* input, unsigned width, unsigned rows,
                              std::span<const core::Bf16RowProjection> projections) const {
        using namespace core::fma_rows;
        if (admits_gemm(input, width, rows, projections)) return true;
        if (!tight_groups && !verify) return bf16_rows_call_admitted(input, width, rows, projections, max_outputs);
        const auto purpose = verify ? Bf16RowsPurpose::verify : Bf16RowsPurpose::automatic;
        return bf16_rows_input_aligned(input) &&
            core::for_each_bf16_projection_group<core::dense_linear::kTightGroupMax>(projections, true,
                [&](auto group) {
                    return bf16_rows_path(width, rows, group, max_outputs, purpose) != Bf16RowsPath::refused &&
                        (!verify || core::image_routes_order_free(input, width, rows, group, true));
                });
    }

    hipError_t enqueue(const float* input, unsigned width, unsigned rows,
                       std::span<const core::Bf16RowProjection> projections, hipStream_t stream) const {
        using namespace core::fma_rows;
        const bool gemm = admits_gemm(input, width, rows, projections);
        if (policy.hip_fixed_wmma() && !gemm)  // the wide verify bit falls back to the tight rows silently
            note_bf16_fixed_fallback(policy.candidate_name(), width, rows, projections.size(), std::cerr);
        const auto purpose = gemm ? Bf16RowsPurpose::fixed_wmma :
            verify ? Bf16RowsPurpose::verify : Bf16RowsPurpose::automatic;
        const auto launch = [&](std::span<const core::Bf16RowProjection> group) {
            return enqueue_bf16_rows(input, width, rows, group, max_outputs, stream, nullptr, purpose, packed_window);
        };
        if (tight_groups && !gemm)
            return core::for_each_bf16_projection_group<core::dense_linear::kTightGroupMax>(projections, hipSuccess, launch);
        return core::for_each_bf16_projection_group<kGroupMax>(projections, hipSuccess, launch);
    }

private:
    [[nodiscard]] bool admits_gemm(const float* input, unsigned width, unsigned rows,
                                   std::span<const core::Bf16RowProjection> projections) const {
        return policy.hip_dense_fixed_wmma(rows) &&
            core::fma_rows::bf16_fixed_wmma_admitted(input, width, rows, projections, max_outputs);
    }
};

inline hipError_t enqueue_resident_hip_dense(const ResidentDensePolicy& policy, const float* input, unsigned width,
    unsigned rows, std::span<const core::Bf16RowProjection> projections, unsigned max_outputs, hipStream_t stream,
    bool packed = false, bool wide = false, bool force_verify = false, bool packed_window = false) {
    using namespace core::fma_rows;
    if (policy.hip_dense_fixed_wmma(rows) && bf16_fixed_wmma_group_admitted(input, width, rows, projections, max_outputs))
        return enqueue_bf16_rows(input, width, rows, projections, max_outputs, stream, nullptr,
                                 Bf16RowsPurpose::fixed_wmma);
    if (policy.hip_fixed_wmma())
        note_bf16_fixed_fallback(policy.candidate_name(), width, rows, projections.size(), std::cerr);
    const auto plan = plan_wide_bf16_verify(input, width, rows, projections, max_outputs, packed, wide, force_verify);
    if (plan == WideBf16Verify::refused)
        throw std::invalid_argument("resident HIP packed decode: wide dense rows require disjoint projections");
    const auto purpose = plan == WideBf16Verify::tight ? Bf16RowsPurpose::verify : Bf16RowsPurpose::automatic;
    return enqueue_bf16_rows(input, width, rows, projections, max_outputs, stream, nullptr, purpose, packed_window);
}

}  // namespace strix::serve

#else
#include "cuda/core/dense/bf16_rows.hpp"

#include <array>
#include <bitset>
#include <cstdio>

namespace strix::serve {

enum class CudaRouterPath { fp32, mma3_fp32, mma_bf16 };

inline void note_cuda_router(unsigned rows, CudaRouterPath path) {
    static const bool trace = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
    if (!trace || rows == 0U || rows > ResidentDensePolicy::wide_rows) return;
    static constexpr std::array names{"fp32", "mma3-fp32", "mma-bf16"};
    static thread_local std::array<std::bitset<ResidentDensePolicy::wide_rows>, names.size()> seen{};
    const auto index = static_cast<std::size_t>(path);
    auto& band = seen[index];
    if (band.test(rows - 1U)) return;
    band.set(rows - 1U);
    std::fprintf(stderr, "strix-cuda-router/v1 path=%s rows=%u\n", names[index], rows);
}

// The FP32 router may switch to the BF16-weight MMA3 tile only as a numerical candidate.
// Unsupported shapes follow the bound FP32 router, including its validation.
template <class Incumbent>
cudaError_t enqueue_resident_cuda_router(const ResidentDensePolicy& policy, ResidentAppendKind kind,
                                        const cuda_core::DenseWeight& weights, unsigned rows,
                                        std::span<const float> input, std::span<float> logits,
                                        cudaStream_t stream, Incumbent incumbent,
                                        core::Bf16Operand operand = core::Bf16Operand::fp32) {
    if (kind != ResidentAppendKind::prefill && policy.prefers_cuda_router(rows) &&
        weights.format == cuda_core::WeightFormat::bf16 &&
        input.size() >= std::size_t{rows} * weights.in && logits.size() >= std::size_t{rows} * weights.out) {
        const core::Bf16RowProjection projection{static_cast<const std::uint16_t*>(weights.data),
                                                 weights.out, logits.data()};
        const auto projections = std::span<const core::Bf16RowProjection>(&projection, 1U);
        const cuda_core::Bf16DenseRowGroup group{input.data(), weights.in, projections};
        if (cuda_core::detail::fused_bf16_rows_admitted(group, rows)) {
            const auto status = cuda_core::dense_big_bf16_fused_rows(group, rows, operand, stream);
            if (status == cudaSuccess)
                note_cuda_router(rows, operand == core::Bf16Operand::bf16_exact ? CudaRouterPath::mma_bf16
                                                                              : CudaRouterPath::mma3_fp32);
            return status;
        }
    }
    const auto status = incumbent(weights, rows, input, logits, stream);
    if (status == cudaSuccess && kind != ResidentAppendKind::prefill) note_cuda_router(rows, CudaRouterPath::fp32);
    return status;
}

}  // namespace strix::serve

#endif
