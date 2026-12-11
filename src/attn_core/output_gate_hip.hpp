#pragma once
// Sigmoid output gate applied after an attention core: out[row][head][d] *= 1 / (1 + exp(-gate[row][head][d])), where
// the gate row of (row, head) starts at gate + (row * heads + head) * gate_stride + gate_offset. A gated model whose
// query projection interleaves q and gate per head (q at +0, gate at +Dim, stride 2 * Dim) binds gate = q_in,
// gate_stride = 2 * Dim, gate_offset = Dim. The expression is the one dense_decode's attend applies in place
// (dense_decode.hpp: o *= 1 / (1 + expf(-g))), so a core whose output equals that walk's pre-gate value gets the same gate
// bits.
// Home: shared (attn_core): no model names; any core output in [row][head][Dim] FP32 takes it.

#include <cstddef>
#include <hip/hip_runtime.h>

namespace strix::attn_core::output_gate {

struct Sigmoid {
    float* out;          // [row][head][dim] FP32, gated in place
    const float* gate;   // gate rows (see above)
    unsigned rows, heads;
    std::size_t gate_stride, gate_offset;
};

template <unsigned Dim>
__global__ void __launch_bounds__(Dim) sigmoid_kernel(Sigmoid a) {
    const unsigned row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float g = a.gate[(std::size_t(row) * a.heads + head) * a.gate_stride + a.gate_offset + d];
    float& o = a.out[(std::size_t(row) * a.heads + head) * Dim + d];
    o *= 1.0F / (1.0F + expf(-g));
}

template <unsigned Dim>
inline hipError_t apply_sigmoid(const Sigmoid& a, hipStream_t stream) {
    static_assert(Dim > 0U && Dim <= 1024U);
    if (!a.out || !a.gate || a.rows == 0U || a.heads == 0U) return hipErrorInvalidValue;
    sigmoid_kernel<Dim><<<dim3(a.rows, a.heads), Dim, 0, stream>>>(a);
    return hipGetLastError();
}

}  // namespace strix::attn_core::output_gate
