#include "controller_block_cuda.hpp"

#include "../common.cuh"
#include "../ptx.cuh"
#include "strix/cuda_core/norms.hpp"
#include "core/controller_mix.hpp"
#include "core/residual_mix.hpp"

namespace strix::cuda_core {
namespace {

namespace plan = core::controller_block;
namespace mix = core::residual_mix::detail;
constexpr unsigned kWidth = kControllerWidth;
constexpr unsigned kRank = plan::kRank;
constexpr unsigned kOperandRegisters = plan::row_regs(kWidth);
constexpr unsigned kInput = 2U * kWidth;
constexpr unsigned kRows = kControllerRowsPerTile;
constexpr unsigned kSplits = kControllerDownSplits;
constexpr unsigned kChunk = kControllerDownChunk;
constexpr unsigned kOutputs = kControllerGateTile;
constexpr unsigned kWarps = kRank / kOutputs;
constexpr unsigned kTileThreads = kWarps * 32U;
constexpr unsigned kGateOutputs = kWarps * kOutputs;
constexpr unsigned kGateBlocks = kWidth / kGateOutputs;
static_assert(kOutputs == 16U && kRows == 8U && kRank % kOutputs == 0U);
static_assert(kWidth % kGateOutputs == 0U);

__global__ void __launch_bounds__(plan::kThreads)
controller_operand_norms(const __grid_constant__ plan::Args a) {
    pdl_wait();
    pdl_trigger();
    __shared__ float reduction[plan::kThreads];
    const unsigned row = blockIdx.x;
    const unsigned half = blockIdx.y;
    const float* input = half == 0U ? a.raw : a.message;
    auto* operands = reinterpret_cast<std::uint16_t*>(a.scratch) + std::size_t{row} * kInput + half * kWidth;
    ops::norm::rmsnorm_row_regs<mix::BankNorm, plan::kThreads, false, kOperandRegisters>(
        reduction, input + std::size_t{row} * kWidth, nullptr, nullptr, nullptr, true,
        kWidth, a.operand_epsilon, nullptr, 0, mix::Bf16OperandImage{operands});
}

// A warp computes 16 outputs across 8 rows. Use the same K32 lane permutation
// as the dense MMA3 tile. The input is already a BF16 image.
template <unsigned Length>
__device__ __forceinline__ void controller_dot_tile(float (&acc)[4], const std::uint16_t* weights,
                                                    const std::uint16_t* input, unsigned stride, unsigned lane) {
    const unsigned weight_row = lane / 4U, k = 8U * (lane % 4U);
    const auto* w0 = reinterpret_cast<const uint4*>(weights + std::size_t{weight_row} * stride + k);
    const auto* w1 = w0 + stride;  // 8 BF16 weight rows
    const auto* x = reinterpret_cast<const uint4*>(input);
    for (unsigned i = 0; i < Length / 32U; ++i) {
        const uint4 a = __ldg(w0 + i * 4U);
        const uint4 b = __ldg(w1 + i * 4U);
        const uint4 v = x ? x[i * 4U] : uint4{};
        cuda::core::ptx::mma_bf16(acc, a.x, b.x, a.y, b.y, v.x, v.y);
        cuda::core::ptx::mma_bf16(acc, a.z, b.z, a.w, b.w, v.z, v.w);
    }
}

__global__ void __launch_bounds__(kTileThreads)
controller_down_partials(const __grid_constant__ plan::Args a) {
    const unsigned split = blockIdx.x, first_row = blockIdx.y * kRows;
    const unsigned lane = threadIdx.x % 32U, warp = threadIdx.x / 32U;
    const unsigned first_output = warp * kOutputs;
    const auto* weights = a.down + std::size_t{first_output} * kInput;
    pdl_wait();
    pdl_trigger();
    const unsigned input_row = first_row + lane / 4U;
    const auto* operands = reinterpret_cast<const std::uint16_t*>(a.scratch);
    const auto* input = input_row < a.rows ? operands + std::size_t{input_row} * kInput + 8U * (lane % 4U)
                                         : nullptr;
    float partial[4]{};
    // Each CTA takes the K32 groups of one incumbent warp. Keep its FP32
    // accumulator across groups, then fold those partials in warp order.
    for (unsigned k = split * kChunk; k < kInput; k += kControllerDownStride)
        controller_dot_tile<kChunk>(partial, weights + k, input ? input + k : nullptr, kInput, lane);
    auto* output = plan::split_rows(a).message + std::size_t{split} * a.rows * kRank;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned row = first_row + 2U * (lane % 4U) + i % 2U;
        const unsigned n = first_output + lane / 4U + 8U * (i / 2U);
        if (row < a.rows) output[std::size_t{row} * kRank + n] = partial[i];
    }
}

__global__ void __launch_bounds__(kRank)
controller_down_reduce(const __grid_constant__ plan::Args a) {
    pdl_wait();
    pdl_trigger();
    const auto state = plan::split_rows(a);
    const auto index = std::size_t{blockIdx.x} * kRank + threadIdx.x;
    const auto stride = std::size_t{a.rows} * kRank;
    float sum = state.message[index];
#pragma unroll
    for (unsigned split = 1U; split < kSplits; ++split)
        sum = __fadd_rn(sum, state.message[std::size_t{split} * stride + index]);
    reinterpret_cast<std::uint16_t*>(state.latent)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
}

__global__ void __launch_bounds__(kTileThreads)
controller_gate_blend(const __grid_constant__ plan::Args a) {
    const unsigned first_row = blockIdx.y * kRows;
    const unsigned lane = threadIdx.x % 32U, warp = threadIdx.x / 32U;
    const unsigned first_output = (blockIdx.x * kWarps + warp) * kOutputs;
    const auto* forget_weights = a.forget + std::size_t{first_output} * kRank;
    const auto* gain_weights = a.gain + std::size_t{first_output} * kRank;
    if (blockIdx.y == 0U) {
        const auto* weights = lane < kOutputs ? forget_weights : gain_weights;
        prefetch_l2(weights + (lane % kOutputs) * kRank);
    }
    pdl_wait();
    pdl_trigger();
    const auto state = plan::split_rows(a);
    const auto* latent = reinterpret_cast<const std::uint16_t*>(state.latent);
    const unsigned input_row = first_row + lane / 4U;
    const auto* input = input_row < a.rows ? latent + std::size_t{input_row} * kRank + 8U * (lane % 4U) : nullptr;
    float forget[4]{}, gain[4]{};
    controller_dot_tile<kRank>(forget, forget_weights, input, kRank, lane);
    controller_dot_tile<kRank>(gain, gain_weights, input, kRank, lane);
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned row = first_row + 2U * (lane % 4U) + i % 2U;
        const unsigned n = first_output + lane / 4U + 8U * (i / 2U);
        if (row < a.rows) {
            const auto idx = std::size_t{row} * kWidth + n;
            // Match the narrow gate reduction's idle warp partials.
            state.controlled[idx] = core::controller_mix(a.raw[idx], a.message[idx],
                __fadd_rn(forget[i], 0.0F), __fadd_rn(gain[i], 0.0F));
        }
    }
}

cudaError_t enqueue_controller_panel(const plan::Args& a, cudaStream_t stream) {
    const unsigned tiles = (a.rows + kRows - 1U) / kRows;
    auto error = launch_pdl(controller_operand_norms, dim3(a.rows, 2U), plan::kThreads, stream, a);
    if (error != cudaSuccess) return error;
    error = launch_pdl(controller_down_partials, dim3(kSplits, tiles), kTileThreads, stream, a);
    if (error != cudaSuccess) return error;
    error = launch_pdl(controller_down_reduce, a.rows, kRank, stream, a);
    if (error != cudaSuccess) return error;
    error = launch_pdl(controller_gate_blend, dim3(kGateBlocks, tiles), kTileThreads, stream, a);
    if (error != cudaSuccess) return error;
    const GroupedView rows{a.rows, 1U, kWidth, kWidth, kWidth};
    return rmsnorm_bf16(a.scratch, rows, a.scale, a.output, rows, a.norm_epsilon, stream);
}

}  // namespace

cudaError_t enqueue_controller_block_wide(const plan::Args& args, cudaStream_t stream) {
    if (!controller_block_wide_admits(args)) return cudaErrorInvalidValue;
    for (unsigned first = 0U; first < args.rows; first += kControllerWideMaxRows) {
        const auto error = enqueue_controller_panel(controller_block_panel(args, first), stream);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

}  // namespace strix::cuda_core
