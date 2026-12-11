#pragma once

#include <cstdint>
#include <limits>

namespace strix::q8_rows {

inline constexpr std::uint32_t kDenseA8Rows = 64U, kDenseA8WideRows = 256U;
inline constexpr std::uint32_t kDenseA8MaxWidth = 8192U;

[[nodiscard]] constexpr bool dense_a8_prefill_width(std::uint64_t width) {
    // Explicit scratch sizes come from the caller. Bound the quantizer's flat item index.
    return width != 0U && width % 64U == 0U &&
           width / 8U <= std::numeric_limits<std::uint32_t>::max() / kDenseA8WideRows;
}

[[nodiscard]] constexpr bool dense_a8_width(std::uint64_t width) {
    return width != 0U && width % 64U == 0U && width <= kDenseA8MaxWidth;
}

}  // namespace strix::q8_rows
