#include "../src/core/ple_value_norm.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

namespace math = strix::core::ple_value_norm;
constexpr std::size_t lanes = 256U;
constexpr float epsilon = 1e-6F;

// Reproduce the separate kernel boundaries, including the FP32 gated buffer.
std::vector<float> separate(const std::vector<float>& values, const std::vector<float>& weights, float gate) {
    std::vector<float> gated(values.size()), result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) gated[i] = values[i] * gate;

    std::array<float, lanes> sums{};
    for (std::size_t i = 0; i < gated.size(); ++i) sums[i % lanes] += gated[i] * gated[i];
    for (std::size_t stride = lanes / 2U; stride > 0U; stride /= 2U)
        for (std::size_t lane = 0; lane < stride; ++lane) sums[lane] += sums[lane + stride];

    const float inverse = 1.0F / std::sqrt(sums[0] / static_cast<float>(values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i) result[i] = gated[i] * inverse * weights[i];
    return result;
}

std::vector<float> fused(const std::vector<float>& values, const std::vector<float>& weights, float gate) {
    std::vector<float> gated(values.size()), result(values.size());
    std::array<float, lanes> sums{};
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        for (std::size_t i = lane; i < values.size(); i += lanes) gated[i] = math::gated_product(values[i], gate);
        for (std::size_t i = lane; i < values.size(); i += lanes) sums[lane] = math::square_add(sums[lane], gated[i]);
    }
    for (std::size_t stride = lanes / 2U; stride > 0U; stride >>= 1U)
        for (std::size_t lane = 0; lane < stride; ++lane) sums[lane] += sums[lane + stride];

    const float inverse = 1.0F / std::sqrt(sums.front() / static_cast<float>(values.size()) + epsilon);
    for (std::size_t lane = 0; lane < lanes; ++lane)
        for (std::size_t i = lane; i < values.size(); i += lanes)
            result[i] = math::scale(gated[i], inverse, weights[i]);
    return result;
}

}  // namespace

int main() {
    for (const std::size_t hidden : {17U, 257U, 2048U, 2560U}) {
        std::vector<float> values(hidden), weights(hidden);
        for (std::size_t i = 0; i < hidden; ++i) {
            values[i] = (static_cast<float>(i % 79U) - 39.0F) * 0.02357F;
            weights[i] = 0.4F + static_cast<float>(i % 41U) * 0.0311F;
        }
        values[0] = -0.0F;
        for (const float gate : {0.0F, 0.137813F, 0.5F, 0.9997F}) {
            const auto reference = separate(values, weights, gate);
            const auto actual = fused(values, weights, gate);
            for (std::size_t i = 0; i < hidden; ++i) {
                if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(reference[i])) {
                    std::cerr << "PLE value norm differs at width " << hidden << ", feature " << i << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}
