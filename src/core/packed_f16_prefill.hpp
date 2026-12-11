#pragma once
// Packed B and preconverted K16 activation panels on the shared FP16 tall GEMM.
// Coefficients round to FP16 at the CTA stage and the FP32 store checks finiteness.
#include "strix/weight/formats/ggml_exact.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::core::packed_f16_prefill {

enum class Kind { unsupported, q4_k, q6_k };

constexpr bool supported(Kind kind, unsigned inputs, unsigned outputs, std::size_t row_bytes) {
    if (kind == Kind::unsupported || inputs == 0U || inputs % 256U != 0U ||
        outputs == 0U || outputs % 16U != 0U) return false;
    const unsigned block_bytes = kind == Kind::q4_k ? 144U : 210U;
    return row_bytes >= std::size_t(inputs / 256U) * block_bytes;
}

} // namespace strix::core::packed_f16_prefill

#if defined(__HIPCC__)
#include "f16_dense_tall_hilo.hpp"

namespace strix::core::packed_f16_prefill {
namespace tall = f16_dense_tall;

template <Kind Format> struct Columns {
    static_assert(Format == Kind::q4_k || Format == Kind::q6_k);
    static constexpr unsigned block_bytes = Format == Kind::q4_k ? 144U : 210U;
    const std::uint8_t* weights;
    const _Float16* input;
    float* output;
    unsigned* failure;
    std::size_t row_bytes;
    unsigned rows, outputs;

    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        return {nullptr, output + std::size_t(i) * 16U, outputs, true};
    }

    __device__ __forceinline__ tall::Half16 fragment(unsigned row, unsigned unit) const {
        return *reinterpret_cast<const tall::Half16*>(input + (std::size_t(unit) * rows + row) * 16U);
    }

    __device__ __forceinline__ void stage(unsigned tile_index, unsigned col, unsigned unit, tall::U4* packed) const {
        // A stage covers 64 coefficients, always inside a single K-quant superblock.
        const auto* block = weights + std::size_t(16U * tile_index + col) * row_bytes +
                            std::size_t(unit / 16U) * block_bytes;
        const unsigned first = (unit % 16U) * 16U;
        using Half8 = _Float16 __attribute__((ext_vector_type(8)));
        unsigned bad = 0U;
#pragma unroll
        for (unsigned i = 0U; i < 8U; ++i) {
            Half8 coeff{};
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned k = first + i * 8U + j;
                const float f = Format == Kind::q4_k ? weight::ggml_exact::q4_k_value(block, k)
                                                    : weight::ggml_exact::q6_k_value(block, k);
                const auto h = static_cast<_Float16>(f);
                bad |= (__builtin_bit_cast(std::uint16_t, h) & 0x7c00U) == 0x7c00U ? 4U : 0U;
                coeff[j] = h;
            }
            packed[i] = __builtin_bit_cast(tall::U4, coeff);
        }
        if (bad) atomicOr(failure, bad);
    }
};

template <Kind Format, unsigned Tiles>
__global__ __launch_bounds__(256) void kernel(Columns<Format> cols, unsigned inputs) {
    __shared__ tall::Storage<Tiles> lds;
    tall::core<Tiles>(nullptr, inputs, cols.rows, cols, lds, tall::hilo::CheckedStore{cols.outputs, cols.failure});
}

template <Kind Format>
inline void launch(Columns<Format> cols, unsigned inputs, hipStream_t stream) {
    const unsigned tiles = cols.outputs / 16U;
    const unsigned row_blocks = (cols.rows + tall::kRows - 1U) / tall::kRows;
    switch (tall::x16_tc(tiles)) {
    case 4: STRIX_HIP_LAUNCH(Rdna3Layout, (kernel<Format, 4>)<<<dim3(row_blocks, tiles / 4U), 256, 0, stream>>>(cols, inputs)); break;
    case 2: STRIX_HIP_LAUNCH(Rdna3Layout, (kernel<Format, 2>)<<<dim3(row_blocks, tiles / 2U), 256, 0, stream>>>(cols, inputs)); break;
    default: STRIX_HIP_LAUNCH(Rdna3Layout, (kernel<Format, 1>)<<<dim3(row_blocks, tiles), 256, 0, stream>>>(cols, inputs)); break;
    }
}

} // namespace strix::core::packed_f16_prefill
#endif
