#pragma once

#include "core/lowprec_hip/q6p32.hpp"
#include "core/lowprec_hip/rdna_wmma.hpp"
#include "core/row_weight_activations.hpp"

namespace strix::lowprec::hip_backend::row_weight_a8 {
namespace wmma = rdna_wmma;

namespace detail {

struct Operand {
    const std::uint8_t* codes;
    const float* scales;
    unsigned width;

    template <int Bits>
    __device__ void load(unsigned row, unsigned k, unsigned, wmma::Int4* out) const {
        static_assert(Bits == 8);
        // K is a multiple of 32; the WMMA K16 panels are complete and aligned.
        const auto* panel = codes + std::size_t{row} * width + k;
        __builtin_memcpy(out, __builtin_assume_aligned(panel, 16), sizeof(*out));
    }

    __device__ float scale(unsigned row, unsigned) const { return scales[row]; }
};

struct Projection {
    Operand a, b;
    w6::detail::PackedProjection output;
    unsigned rows, columns, inner;

    __device__ unsigned group_end(unsigned) const { return inner; }

    __device__ float fold(float, int dot, float sa, float sb) const {
        return __fmul_rn(static_cast<float>(dot), __fmul_rn(sa, sb));
    }

    __device__ void store(unsigned row, unsigned column, float value) const {
        output.output[std::size_t{row} * output.pitch + column] = w6::detail::finish(output, value);
    }
};

} // namespace detail

[[nodiscard]] inline hipError_t enqueue(w6::detail::PackedProjection output,
    row_weight_activations::Rows activations, unsigned rows, hipStream_t stream) {
    if (output.width % 32U != 0U || output.width == 0U || output.width > kTensorInt8DotMaxK ||
        rows == 0U || output.outputs == 0U || output.pitch < output.outputs ||
        !output.output || !output.bytes || !output.row_scales || !activations.codes || !activations.scales)
        return hipErrorInvalidValue;
    const detail::Projection p{{activations.codes, activations.scales, output.width},
        {output.bytes, output.row_scales, output.width}, output, rows, output.outputs, output.width};
    if (rows <= 32U)
        return wmma::launch<8, wmma::Schedule<1U, 1U, 2U>, false>(p, stream);
    return wmma::launch<8, wmma::Prefill, false>(p, stream);
}

} // namespace strix::lowprec::hip_backend::row_weight_a8
