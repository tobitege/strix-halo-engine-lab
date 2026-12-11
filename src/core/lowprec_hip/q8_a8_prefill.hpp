#pragma once

#include "hip_q8_rows_gemv.hpp"
#include "strix/hip/legacy_launch.hpp"

namespace strix::q8_rows {

// Contiguous Q8_0 weights and FP32 rows. Scratch belongs to the calling queue.
template <unsigned Rows>
struct DenseA8RowMajor {
    static constexpr unsigned rows = Rows;
    using Input = float;
    Segments segments;
    const float* input;
    float* output;
    unsigned width, outputs, live;

    __device__ const float* row_input(unsigned row) const {
        return input + std::size_t(row < live ? row : 0U) * width;
    }
    __device__ void store(unsigned column, unsigned row, float value) const {
        if (row < live) output[std::size_t(row) * outputs + column] = value;
    }
};

inline void launch_q8_a8_prefill(const void* weights, const float* input, float* output,
                                 unsigned rows, unsigned width, unsigned outputs,
                                 const DenseA8Slot& slot, hipStream_t stream) {
    const auto weights_segments = segments({{weights, outputs}});
    const auto tile = [&]<unsigned Size>(unsigned first, unsigned live) {
        const DenseA8RowMajor<Size> site{weights_segments, input + std::size_t(first) * width,
            output + std::size_t(first) * outputs, width, outputs, live};
        const unsigned items = Size * (width / 8U);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<DenseA8RowMajor<Size>>,
            dim3(1U + (items - 1U) / kThreads), dim3(kThreads), 0, stream, site, slot.codes, slot.deltas);
        launch_dense_a8_projection(site, slot, stream);
    };
    unsigned first = 0U;
    for (; rows - first >= kDenseA8WideRows; first += kDenseA8WideRows)
        tile.template operator()<kDenseA8WideRows>(first, kDenseA8WideRows);
    for (; rows - first >= kDenseA8Rows; first += kDenseA8Rows)
        tile.template operator()<kDenseA8Rows>(first, kDenseA8Rows);
    const unsigned tail = rows - first;
    if (tail > 16U) tile.template operator()<kDenseA8Rows>(first, tail);
    else if (tail != 0U) tile.template operator()<16U>(first, tail);
}

}  // namespace strix::q8_rows
