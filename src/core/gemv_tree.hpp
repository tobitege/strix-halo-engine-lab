#pragma once
// Block-tree scalar GEMV: the reference projection topology of the HIP launchers (GDN, PLE,
// indexed attention, shared and routed experts, LM head). One block of Threads lanes per output
// row; lane t accumulates features t, t + Threads, ... in ascending order as
// sum = sum + activation * weight in FP32, then an LDS tree with strides Threads / 2 .. 1 folds the
// Threads leaves into scratch[0]. The order is the shared body's (gemv_tree.inc); a binding supplies
// only operands and the epilogue, so every binding keeps the same leaves and the same tree.
//
// Binding trait for rows_kernel (all static, device):
//   using Input, Output; static constexpr std::uint32_t threads;
//   float activation(const Input* input, std::uint32_t feature)
//   float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature)
//   A layout with a short final row group may also take the output width before row.
//   Output finish(float sum)
// Kernels with another prologue (route lookup, address resolution) or a read-modify-write epilogue
// include the textual body gemv_tree.inc in their own body with their operand macros.
#include <cstdint>

#include <hip/hip_runtime.h>

namespace strix::core::gemv_tree {

// output[row] = finish(sum over features of activation * weight(row)), one block per row.
template <class Binding>
__global__ void rows_kernel(const typename Binding::Input* input, const void* weights, std::uint32_t input_width,
                            std::uint32_t output_width, typename Binding::Output* output) {
    const auto out = static_cast<std::uint32_t>(blockIdx.x);
    if (out >= output_width) {
        return;
    }

    __shared__ float scratch[Binding::threads];
#define GEMV_TREE_THREADS Binding::threads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH input_width
#define GEMV_TREE_ACTIVATION(f) Binding::activation(input, f)
    const auto weight_at = [&](std::uint32_t feature) {
        if constexpr (requires { Binding::weight(weights, input_width, output_width, out, feature); })
            return Binding::weight(weights, input_width, output_width, out, feature);
        else
            return Binding::weight(weights, input_width, out, feature);
    };
#define GEMV_TREE_WEIGHT(f) weight_at(f)
#include "gemv_tree.inc"

    if (threadIdx.x == 0) {
        output[out] = Binding::finish(scratch[0]);
    }
}
// Draft-step stage gate (strix/spec/mtp/hip_mtp_stage_gate.hpp): rows_kernel's rows (the same textual body),
// exiting at entry once the armed chain's cut word `halt` is non-zero (nullptr = ungated).
template <class Binding>
__global__ void gated_rows_kernel(const typename Binding::Input* input, const void* weights, std::uint32_t input_width,
                                  std::uint32_t output_width, typename Binding::Output* output, const std::uint32_t* halt) {
    if (halt && *halt) {
        return;
    }
    const auto out = static_cast<std::uint32_t>(blockIdx.x);
    if (out >= output_width) {
        return;
    }

    __shared__ float scratch[Binding::threads];
#define GEMV_TREE_THREADS Binding::threads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH input_width
#define GEMV_TREE_ACTIVATION(f) Binding::activation(input, f)
#define GEMV_TREE_WEIGHT(f) Binding::weight(weights, input_width, out, f)
#include "gemv_tree.inc"

    if (threadIdx.x == 0) {
        output[out] = Binding::finish(scratch[0]);
    }
}

// rows_kernel for R activation rows of one weight matrix (input row r at input + r * input_stride, output row r at
// output + r * output_stride): each block loads its weight row once and runs, per activation row, the leaves and the
// tree of gemv_tree.inc (sum = sum + activation * weight from +0 in ascending feature order per lane, then strides
// Threads / 2 .. 1). Every output therefore equals rows_kernel's for that row; only the weight traffic is shared.
template <class Binding, unsigned R>
__global__ void multi_rows_kernel(const typename Binding::Input* input, std::uint32_t input_stride, const void* weights,
                                  std::uint32_t input_width, std::uint32_t output_width, typename Binding::Output* output,
                                  std::uint32_t output_stride) {
    static_assert(R >= 1U && R <= 4U, "multi_rows_kernel keeps at most four rows in registers");
    const auto out = static_cast<std::uint32_t>(blockIdx.x);
    if (out >= output_width) {
        return;
    }
    __shared__ float scratch[R][Binding::threads];
    float sum[R];
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        sum[r] = 0.0F;
    }
    for (std::uint32_t feature = static_cast<std::uint32_t>(threadIdx.x); feature < input_width;
         feature += Binding::threads) {
        const float weight = Binding::weight(weights, input_width, out, feature);
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            sum[r] += Binding::activation(input + static_cast<std::uint64_t>(r) * input_stride, feature) * weight;
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        scratch[r][threadIdx.x] = sum[r];
    }
    __syncthreads();
    for (std::uint32_t stride = Binding::threads / 2U; stride > 0; stride >>= 1U) {
        if (threadIdx.x < stride) {
#pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                scratch[r][threadIdx.x] += scratch[r][threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            output[static_cast<std::uint64_t>(r) * output_stride + out] = Binding::finish(scratch[r][0]);
        }
    }
}

}  // namespace strix::core::gemv_tree
