#pragma once
// Two weight matrices that share one input, in one launch: CTA b < rows0 computes row b of w0 into out0, otherwise
// row b - rows0 of w1 into out1. The per-row arithmetic is the caller's row trait (a device functor), so each output
// keeps the chain of the single-matrix kernel that runs the same trait; only the launch count changes.
//
// Row trait: `__device__ void operator()(const W* weights, std::uint32_t row, Out* output) const`, carrying its own
// input pointer and widths. Grid: rows0 + rows1 CTAs of Threads lanes.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::core::rows_pair {

template <std::uint32_t Threads, class Row, class W, class Out>
__global__ __launch_bounds__(Threads) void kernel(
    Row row, const W* weights0, const W* weights1, std::uint32_t rows0, std::uint32_t rows1, Out* output0,
    Out* output1) {
    const auto block = static_cast<std::uint32_t>(blockIdx.x);
    if (block >= rows0 + rows1) return;
    if (block < rows0) row(weights0, block, output0);
    else row(weights1, block - rows0, output1);
}

}  // namespace strix::core::rows_pair
