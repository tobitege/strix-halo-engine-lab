#pragma once

// Narrow an unpadded FP32 coefficient matrix for the shared dense HIP WMMA.
// The FP32 mix output is consumed by the model's existing HC epilogue.
// Coefficient source (trait): NarrowF32 converts the FP32 matrix in every CTA; ResidentF16 reads the FP16 image the
// coefficient bank (strix/hc/hc_coeff_bank.hpp) prepared once at load with the same narrow8, so both sources give the
// same operands and the same output bits. The image keeps the [Outputs][Inputs] layout of the FP32 matrix.
#include "core/f16_dense_tall.hpp"

#include <cstdint>

namespace strix::core::hc::prompt_wmma {
namespace tall = f16_dense_tall;
using Half8 = _Float16 __attribute__((ext_vector_type(8)));

// The one FP32 -> FP16 coefficient conversion (round to nearest even) of the projection and of its bank.
__device__ __forceinline__ Half8 narrow8(const float* src) {
    Half8 w{};
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) w[j] = static_cast<_Float16>(src[j]);
    return w;
}

struct NarrowF32 {
    using Elem = float;
    __device__ __forceinline__ static Half8 read8(const float* src) { return narrow8(src); }
};
struct ResidentF16 {
    using Elem = _Float16;
    __device__ __forceinline__ static Half8 read8(const _Float16* src) { return *reinterpret_cast<const Half8*>(src); }
};

template <unsigned Inputs, unsigned Outputs, bool Normalize, class Source = NarrowF32>
struct Columns {
    const float* x;
    const typename Source::Elem* fn;
    const float* rr;
    float* z;

    static constexpr unsigned kInputs = Inputs;
    static constexpr unsigned kWaves = 4;
    static constexpr unsigned kTiles = Outputs <= 16U ? 1U : 2U;
    static_assert(Inputs != 0U && Inputs % 128U == 0U);
    static_assert(Outputs != 0U && Outputs <= 32U);

    __device__ __forceinline__ tall::ColumnTile tile(unsigned t) const {
        return {nullptr, z + 16U * t, Outputs, true};
    }

    __device__ __forceinline__ void stage(unsigned t, unsigned col, unsigned unit, tall::U4* packed) const {
        const unsigned output = 16U * t + col;
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) {
            Half8 w{};
            if (output < Outputs) w = Source::read8(fn + std::size_t{output} * Inputs + unit * 16U + i * 8U);
            packed[i] = __builtin_bit_cast(tall::U4, w);
        }
    }

    struct RawRow {
        tall::detail::RowRaw x;
        float inv_rms;
    };
    __device__ __forceinline__ RawRow fragment_load(unsigned row, unsigned unit) const {
        const auto* src = reinterpret_cast<const unsigned char*>(x + std::size_t{row} * Inputs);
        if constexpr (Normalize) return {tall::detail::row_raw(src, unit * 64U), rr[row]};
        else return {tall::detail::row_raw(src, unit * 64U), 1.0F};
    }
    __device__ __forceinline__ tall::Half16 fragment_half(const RawRow& raw) const {
        auto row = raw.x;
        if constexpr (Normalize) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) row.f[i] *= raw.inv_rms;
        }
        return tall::detail::row_half(row);
    }
    __device__ __forceinline__ tall::Half16 fragment(unsigned row, unsigned unit) const {
        return fragment_half(fragment_load(row, unit));
    }
};

template <unsigned Outputs> struct Store : tall::RawStore {
    struct Output {
        Tile tile;
        bool live;
    };
    __device__ __forceinline__ Output open(unsigned tile, const tall::ColumnTile& col, unsigned lane_col) const {
        return {tall::RawStore::open(tile, col, lane_col), tile * 16U + lane_col < Outputs};
    }
    __device__ __forceinline__ void put(const Output& o, unsigned row, float v) const {
        if (o.live) tall::RawStore::put(o.tile, row, v);
    }
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

template <class C, unsigned Outputs>
__global__ __launch_bounds__(32U * C::kWaves) void projection(C cols, unsigned rows) {
    __shared__ tall::Storage<C::kTiles> lds;
    tall::core<C::kTiles>(cols.x, C::kInputs, rows, cols, lds, Store<Outputs>{});
}

template <unsigned Inputs, unsigned Outputs, bool Normalize, class Source = NarrowF32>
void launch(const float* x, const typename Source::Elem* fn, const float* rr, float* z, unsigned rows, hipStream_t stream) {
    if (rows == 0U) return;
    using C = Columns<Inputs, Outputs, Normalize, Source>;
    constexpr unsigned tile_rows = 16U * C::kWaves;
    const C cols{x, fn, rr, z};
    const dim3 grid(1U + (rows - 1U) / tile_rows);
    STRIX_HIP_LAUNCH(Rdna3Layout, projection<C, Outputs><<<grid, 32U * C::kWaves, 0, stream>>>(cols, rows));
}

// Same projection with the FP16 image of fn (bank slot, 16-byte aligned, [Outputs][Inputs]).
template <unsigned Inputs, unsigned Outputs, bool Normalize>
void launch_resident(const float* x, const std::uint16_t* fn16, const float* rr, float* z, unsigned rows, hipStream_t stream) {
    launch<Inputs, Outputs, Normalize, ResidentF16>(x, reinterpret_cast<const _Float16*>(fn16), rr, z, rows, stream);
}

template <class Half>
__global__ __launch_bounds__(256) void narrow_bank_kernel(const float* src, Half* dst, std::uint64_t groups) {
    const std::uint64_t g = std::uint64_t{blockIdx.x} * 256U + threadIdx.x;
    if (g < groups) *reinterpret_cast<Half8*>(dst + g * 8U) = narrow8(src + g * 8U);
}

// One bank slot: elements % 8 == 0 (the bank plan refuses other counts), dst 16-byte aligned.
inline void narrow_bank(const float* src, std::uint16_t* dst, std::uint64_t elements, hipStream_t stream) {
    const std::uint64_t groups = elements / 8U;
    if (groups == 0U) return;
    const dim3 grid(static_cast<unsigned>((groups + 255U) / 256U));
    STRIX_HIP_LAUNCH(Rdna3Layout, narrow_bank_kernel<_Float16><<<grid, 256, 0, stream>>>(src, reinterpret_cast<_Float16*>(dst), groups));
}
}  // namespace strix::core::hc::prompt_wmma
