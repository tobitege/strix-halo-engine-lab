#pragma once

#include "strix/numeric/bf16_bits.hpp"

#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_ACT_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_GDN_ACT_INLINE inline
#endif

namespace strix::gdn_prefill {

namespace bf16 = numeric::bf16_bits;

template <class Storage>
STRIX_GDN_ACT_INLINE void store_activation(Storage& dst, float value) noexcept {
    static_assert(std::is_same_v<Storage, float> || std::is_same_v<Storage, std::uint16_t>);
    if constexpr (std::is_same_v<Storage, float>) dst = bf16::round_bf16(value);
    else dst = bf16::float_to_bf16(value);
}

// Reuse the R1 projection region. The convolved, normalized Q/K still occupy their FP32
// slots. Raw Q/K/V and Z are packed after them. The unfused convolution also stores
// convolved V in the raw V slots, since its SiLU result is already BF16-rounded.
struct CompactActivations {
    std::uint16_t* qkv = nullptr;
    std::uint16_t* z = nullptr;
    std::uint64_t stride = 0;  // BF16 elements

    STRIX_GDN_ACT_INLINE std::uint16_t* qkv_row(std::uint64_t row) const noexcept { return qkv + row * stride; }
    STRIX_GDN_ACT_INLINE std::uint16_t* z_row(std::uint64_t row) const noexcept { return z + row * stride; }
};

inline CompactActivations compact_activations(float* qkv, std::uint64_t stride, std::uint64_t qk_width,
                                              std::uint64_t conv_width, std::uint64_t value_width) noexcept {
    // The incumbent projection region has conv_width + value_width FP32 elements.
    if (qk_width > (conv_width + value_width) / 2U || conv_width + value_width > stride) return {};
    auto* raw = reinterpret_cast<std::uint16_t*>(qkv + qk_width);
    return {raw, raw + conv_width, stride * 2U};
}

// Two adjacent BF16 values packed in one 32-bit word as loaded from the compact rows (lower address = low half).
// The lanes kernel keeps prefetched value quads as two such words and widens them only when it writes the stage,
// so a quad holds two registers between the load and the commit. Widening is bf16_to_float of each half (exact).
STRIX_GDN_ACT_INLINE float widen_bf16_low(std::uint32_t pair) noexcept { return __builtin_bit_cast(float, pair << 16U); }
STRIX_GDN_ACT_INLINE float widen_bf16_high(std::uint32_t pair) noexcept {
    return __builtin_bit_cast(float, pair & 0xffff0000U);
}

struct StridedRows {
    float* qkv; float* z; float* beta; float* gate; float* core; std::uint64_t stride;
    CompactActivations compact{};

    STRIX_GDN_ACT_INLINE std::uint16_t raw(std::uint64_t row, std::uint64_t channel) const noexcept {
        return compact.qkv ? compact.qkv_row(row)[channel] : bf16::float_to_bf16(qkv[row * stride + channel]);
    }

    STRIX_GDN_ACT_INLINE void store_conv(std::uint64_t row, std::uint64_t channel, float value, bool qk) const noexcept {
        if (compact.qkv && !qk) store_activation(compact.qkv_row(row)[channel], value);
        else qkv[row * stride + channel] = value;
    }

    STRIX_GDN_ACT_INLINE float value(std::uint64_t row, std::uint64_t channel) const noexcept {
        return compact.qkv ? bf16::bf16_to_float(compact.qkv_row(row)[channel]) : qkv[row * stride + channel];
    }

    STRIX_GDN_ACT_INLINE float gate_z(std::uint64_t row, std::uint64_t channel) const noexcept {
        return compact.z ? bf16::bf16_to_float(compact.z_row(row)[channel]) : z[row * stride + channel];
    }
};

}  // namespace strix::gdn_prefill

#undef STRIX_GDN_ACT_INLINE
