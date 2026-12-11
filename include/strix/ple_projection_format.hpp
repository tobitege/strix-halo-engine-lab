#pragma once

#include <cstdint>

namespace strix::ple_projection {

inline constexpr std::uint32_t ggml_q8_0 = 8U;
inline constexpr std::uint32_t ggml_bf16 = 30U;

constexpr bool q8_gemv(std::uint32_t type, std::uint32_t width) noexcept {
    return type == ggml_q8_0 && width % 32U == 0U;
}

enum class Rows { scalar, q8_0, bf16 };

constexpr Rows rows(std::uint32_t key, std::uint32_t value, std::uint32_t width,
                   bool aligned, bool stride_fits, bool bf16_rows = true) noexcept {
    if (key != value) return Rows::scalar;
    if (q8_gemv(key, width)) return Rows::q8_0;
    if (bf16_rows && key == ggml_bf16 && width % 8U == 0U && aligned && stride_fits) return Rows::bf16;
    return Rows::scalar;
}

}  // namespace strix::ple_projection
