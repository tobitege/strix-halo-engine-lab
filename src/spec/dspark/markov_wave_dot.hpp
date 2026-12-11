#pragma once

#include <array>
#include <cstdint>

namespace strix::spec::dspark {

// The rank-256 Markov correction: eight ordered products per lane, then the
// wave's XOR tree. Callers supply the operand order and storage decoder.
template<class Left, class Right>
[[nodiscard]] inline float markov_wave_dot_256(Left left, Right right) noexcept {
    std::array<float, 32> lanes{};
    for (std::uint32_t lane = 0; lane < 32U; ++lane) {
        float sum = 0.0F;
        for (std::uint32_t element = 0; element < 8U; ++element) {
            const auto index = lane * 8U + element;
            sum = sum + left(index) * right(index);
        }
        lanes[lane] = sum;
    }
    for (std::uint32_t distance = 16U; distance != 0U; distance >>= 1U) {
        std::array<float, 32> next{};
        for (std::uint32_t lane = 0; lane < 32U; ++lane)
            next[lane] = lanes[lane] + lanes[lane ^ distance];
        lanes = next;
    }
    return lanes[0];
}

} // namespace strix::spec::dspark
