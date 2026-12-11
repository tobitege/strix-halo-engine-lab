#include "virtual_q8_oracle.hpp"

#include <array>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {
struct Q8Block {
    float scale; // Widened FP16 scale.
    std::array<std::int8_t, 32> codes;
};

using Window = std::array<std::vector<float>, 8>;

// CPU emulation of a wave's Q8 panel. Each output owns one independent tree
// per token. Scatter in the device code changes lane ownership, not the tree.
template <std::size_t Rows>
std::array<float, Rows> panel_dot(const std::vector<Q8Block>& weights, const Window& input) {
    using Wave = std::array<std::array<float, 8>, 32>;
    std::array<Wave, Rows> sums{};
    for (std::size_t block = 0; block < weights.size(); ++block) {
        const auto& weight = weights[block];
        for (std::size_t code = 0; code < weight.codes.size(); ++code) {
            const auto feature = 32U * block + code;
            const auto lane = (feature / 8U) % 32U;
            const auto leaf = feature % 8U;
            const float coefficient = weight.scale * static_cast<float>(weight.codes[code]);
            for (std::size_t row = 0; row < Rows; ++row) {
                auto& sum = sums[row][lane][leaf];
                sum = std::fma(input[row][feature], coefficient, sum);
            }
        }
    }
    std::array<float, Rows> result{};
    for (std::size_t row = 0; row < Rows; ++row) {
        auto& wave = sums[row];
        for (std::size_t distance = 16; distance; distance /= 2U)
            for (std::size_t lane = 0; lane < distance; ++lane)
                for (std::size_t leaf = 0; leaf < 8; ++leaf)
                    wave[lane][leaf] += wave[lane + distance][leaf];
        for (std::size_t distance = 4; distance; distance /= 2U)
            for (std::size_t leaf = 0; leaf < distance; ++leaf)
                wave[0][leaf] += wave[0][leaf + distance];
        result[row] = wave[0][0];
    }
    return result;
}

template <std::size_t Rows = 1>
bool check_panels(const std::vector<Q8Block>& weights, const Window& input,
    const std::array<std::uint32_t, 8>& expected, bool bf16) {
    const auto actual = panel_dot<Rows>(weights, input);
    for (std::size_t row = 0; row < Rows; ++row) {
        if (std::bit_cast<std::uint32_t>(actual[row]) == expected[row]) continue;
        std::cerr << "Q8 panel mismatch: width=" << input[row].size() << " rows=" << Rows
                  << " row=" << row << " bf16_input=" << bf16 << '\n';
        return false;
    }
    if constexpr (Rows < 8U) return check_panels<Rows + 1U>(weights, input, expected, bf16);
    return true;
}

bool verify_q8_panels() {
    std::mt19937 random(0x513256U);
    bool detected = false;
    for (const std::size_t width : {32U, 288U, 512U, 2048U, 4096U}) {
        std::vector<Q8Block> weights(width / 32U);
        for (auto& block : weights) {
            block.scale = std::ldexp(1.0F + static_cast<float>(random() % 1024U) / 1024.0F,
                static_cast<int>(random() % 16U) - 10);
            for (auto& code : block.codes) code = static_cast<std::int8_t>(static_cast<int>(random() % 256U) - 128);
        }
        std::vector<float> decoded(width);
        for (std::size_t i = 0; i < width; ++i)
            decoded[i] = weights[i / 32U].scale * static_cast<float>(weights[i / 32U].codes[i % 32U]);
        for (const bool bf16 : {false, true}) {
            Window input;
            std::array<std::uint32_t, 8> expected{};
            for (std::size_t row = 0; row < input.size(); ++row) {
                input[row].resize(width);
                for (auto& value : input[row]) {
                    const auto sign = (random() & 1U) ? 1.0F : -1.0F;
                    value = sign * std::ldexp(1.0F + static_cast<float>(random() % 2048U) / 2048.0F,
                        static_cast<int>(random() % 28U) - 14);
                    if (bf16) value = std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) & 0xffff0000U);
                }
                expected[row] = std::bit_cast<std::uint32_t>(virtual_q8_test::legacy_oracle(input[row], decoded));
                detected |= expected[row] != std::bit_cast<std::uint32_t>(virtual_q8_test::legacy_oracle(
                    input[row], decoded, virtual_q8_test::Mutation::local_first));
            }
            if (!check_panels(weights, input, expected, bf16)) return false;
        }
    }
    if (!detected) std::cerr << "Q8 panel fixture missed the tree-order negative control\n";
    return detected;
}
} // namespace

int main() {
    using virtual_q8_test::Mutation;
    constexpr std::array mutants{Mutation::local_first, Mutation::cross_reverse,
        Mutation::local_reverse, Mutation::wrong_mapping, Mutation::descending_leaves,
        Mutation::negative_zero, Mutation::first_product, Mutation::unfused};
    std::array<bool, mutants.size()> detected{};
    std::mt19937 random(0x256032U);
    std::vector<float> input(768), weights(768);
    const auto assess = [&] {
        const auto expected = std::bit_cast<std::uint32_t>(virtual_q8_test::legacy_oracle(input, weights));
        for (std::size_t index = 0; index < mutants.size(); ++index)
            detected[index] = detected[index] || std::bit_cast<std::uint32_t>(
                virtual_q8_test::legacy_oracle(input, weights, mutants[index])) != expected;
    };
    for (unsigned trial = 0; trial < 200; ++trial) {
        for (std::size_t feature = 0; feature < input.size(); ++feature) {
            const auto sign = (random() & 1U) ? 1.0F : -1.0F;
            input[feature] = sign * std::ldexp(1.0F + static_cast<float>(random() % 1024U) / 1024.0F,
                static_cast<int>(random() % 41U) - 20);
            const float scale = std::ldexp(1.0F + static_cast<float>(random() % 1024U) / 1024.0F,
                static_cast<int>(random() % 16U) - 10);
            weights[feature] = scale * static_cast<float>(static_cast<int>(random() % 256U) - 128);
        }
        assess();
    }
    std::fill(input.begin(), input.end(), -1.0F);
    std::fill(weights.begin(), weights.end(), 0.0F);
    assess();
    if (std::bit_cast<std::uint32_t>(virtual_q8_test::legacy_oracle(input, weights)) != 0U) return 2;
    std::fill(input.begin(), input.end(), 0.0F);
    std::fill(weights.begin(), weights.end(), 1.0F);
    input[0] = -(1.0F + std::ldexp(1.0F, -10) + std::ldexp(1.0F, -23));
    input[256] = 1.0F + std::ldexp(1.0F, -23);
    weights[256] = 1.0F + std::ldexp(1.0F, -10);
    assess();
    for (std::size_t index = 0; index < detected.size(); ++index) {
        if (!detected[index]) {
            std::cerr << "Undetected oracle mutant " << index << '\n';
            return 1;
        }
    }
    std::cout << "CPU legacy Q8 oracle: all eight mutation controls detected\n";
    if (!verify_q8_panels()) return 1;
    std::cout << "CPU Q8 panels: rows 1..8 match the one-row oracle bitwise (FP32 and BF16 input)\n";
    return 0;
}
