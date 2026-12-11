#pragma once

#include "core/dense_linear.hpp"

namespace strix::core::dense_linear {
namespace detail {

template <weight_decode::Format Format, class Store>
__global__ __launch_bounds__(128) void pair_rows_kernel(View first, View second, const float* input, float* output, Store store) {
    body<1U, 1U, Format, Epilogue::store_tight_rows>(first, second, input, output, 1U, blockIdx.x,
                                                   nullptr, nullptr, nullptr, store);
}

template <weight_decode::Format Format, class Store>
__global__ __launch_bounds__(128) void slot_pair_rows_kernel(
    SlotRows group, const std::uint32_t* ids, const float* input, float* output, Store store) {
    const unsigned slot = blockIdx.y;
    const unsigned expert = ids[slot];
    const View gate{group.table[0][expert], group.inputs, group.outputs, group.row_bytes};
    const View up{group.table[1][expert], group.inputs, group.outputs, group.row_bytes};
    body<1U, 1U, Format, Epilogue::store_tight_rows>(
        gate, up, input + std::size_t{slot / group.input_divisor} * group.inputs,
        output + std::size_t{slot} * group.outputs, 1U, blockIdx.x, nullptr, nullptr, nullptr, store);
}

inline bool valid_pair_view(weight_decode::Format format, unsigned inputs, unsigned outputs, std::size_t row_bytes) {
    return inputs != 0U && outputs != 0U && outputs <= 0x7FFFFFFFU &&
           inputs % weight_decode::block_elements(format) == 0U && row_bytes == weight_decode::row_bytes(format, inputs);
}

}  // namespace detail

// One row. Inputs, weights and output must be disjoint. No separate projection
// images are written. The store policy determines the numerical boundaries.
template <class Store>
hipError_t enqueue_pair_rows(weight_decode::Format format, View first, View second, const float* input,
                             float* output, Store store, hipStream_t stream) {
    if (!first.data || !second.data || !input || !output || first.inputs != second.inputs ||
        first.outputs != second.outputs || first.row_bytes != second.row_bytes ||
        !detail::valid_pair_view(format, first.inputs, first.outputs, first.row_bytes)) return hipErrorInvalidValue;
    const unsigned blocks = 1U + (first.outputs - 1U) / 4U;
    const auto run = [&]<weight_decode::Format F>() {
        detail::pair_rows_kernel<F><<<blocks, 128, 0, stream>>>(first, second, input, output, store);
        return hipGetLastError();
    };
    switch (format) {
    case weight_decode::Format::bf16: return run.template operator()<weight_decode::Format::bf16>();
    case weight_decode::Format::e4m3_b128: return run.template operator()<weight_decode::Format::e4m3_b128>();
    case weight_decode::Format::mxfp4_b32: return run.template operator()<weight_decode::Format::mxfp4_b32>();
    default: return hipErrorInvalidValue;
    }
}

// Slot-sweep path. Each slot's two matrices have the same tight row shape.
template <class Store>
hipError_t enqueue_slot_gate_up(weight_decode::Format format, const SlotRows& group, unsigned slots,
                                const std::uint32_t* ids, const float* input, float* output, Store store,
                                hipStream_t stream) {
    if (!group.table[0] || !group.table[1] || !ids || !input || !output || slots == 0U ||
        slots > 65535U || group.input_divisor == 0U ||
        !detail::valid_pair_view(format, group.inputs, group.outputs, group.row_bytes)) return hipErrorInvalidValue;
    const dim3 grid(1U + (group.outputs - 1U) / 4U, slots);
    const auto run = [&]<weight_decode::Format F>() {
        detail::slot_pair_rows_kernel<F><<<grid, 128, 0, stream>>>(group, ids, input, output, store);
        return hipGetLastError();
    };
    switch (format) {
    case weight_decode::Format::mxfp4_b32: return run.template operator()<weight_decode::Format::mxfp4_b32>();
    case weight_decode::Format::sp2_b32: return run.template operator()<weight_decode::Format::sp2_b32>();
    default: return hipErrorInvalidValue;
    }
}

}  // namespace strix::core::dense_linear
