#include "core/gemv_rows.hpp"
#include "core/q8_0_transpose.hpp"
#include "core/q8_c1_geometry.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using strix::core::gemv_rows::ShortQ8;
namespace q8 = strix::core::q8_0;
namespace c1 = strix::core::q8_c1;
namespace bf16 = strix::numeric::bf16_bits;

using Row = std::array<float, 512>;
using Leaves = std::array<float, 256>;

// CPU oracle of the incumbent virtual-256 lane tree: reduce each leaf across
// lanes 16/8/4/2/1, then combine the eight leaves 4/2/1.
float reduce(Leaves leaves) {
    for (unsigned distance = 128U; distance != 0U; distance /= 2U)
        for (unsigned i = 0; i < distance; ++i) leaves[i] = leaves[i + distance] + leaves[i];
    return leaves[0];
}

float per_row(const std::uint8_t* weights, unsigned out, std::span<const float> input, bool reverse = false) {
    Leaves leaves{};
    for (unsigned k = 0; k < input.size(); ++k) {
        const unsigned feature = reverse ? (k + 256U) % 512U : k;
        auto& acc = leaves[feature % 256U];
        acc = std::fma(input[feature], q8::value(weights, input.size(), out, feature), acc);
    }
    return reduce(leaves);
}

template <unsigned Codes>
c1::PackedCodes host_load(const std::uint8_t* group, unsigned start) {
    const auto window = c1::code_window<Codes>(start);
    if (window.offset % 4U != 0U || window.offset + 2U * Codes > c1::group_bytes)
        throw std::runtime_error("wide Q8 load escapes its group");
    std::array<std::uint32_t, Codes / 2U> words{};
    for (unsigned word = 0; word < words.size(); ++word)
        for (unsigned byte = 0; byte < 4U; ++byte)
            words[word] |= static_cast<std::uint32_t>(group[window.offset + word * 4U + byte]) << (8U * byte);
    return c1::unpack_codes<Codes>(window, words);
}

void verify_c1_geometry() {
    static_assert(c1::wide_rows(2048U, 0x1000U) && c1::wide_rows(512U, 0x1000U));
    static_assert(!c1::wide_rows(0U, 0x1000U) && !c1::wide_rows(544U, 0x1000U));
    static_assert(!c1::wide_rows(512U, 0x1002U) && !c1::wide_rows(512U, 0U));
    static_assert(c1::blocks_for(248320U, 8U * c1::rows_per_wave) == 15520U);
    static_assert(c1::blocks_for(256U, c1::hc_split_rows) + c1::blocks_for(4U, c1::hc_split_rows) == 130U);
    static_assert(c1::blocks_for(256U, c1::hc_ordered_rows) + c1::blocks_for(4U, c1::hc_ordered_rows) == 65U);

    using Stage = c1::HcUpStage;
    std::array<unsigned, Stage::words * c1::lanes> visits{};
    for (unsigned lane = 0; lane < c1::lanes; ++lane)
        for (unsigned word = 0; word < Stage::words; ++word)
            ++visits.at(Stage::offset(lane, word) / Stage::load_bytes);
    for (const auto count : visits)
        if (count != 1U) throw std::runtime_error("HC up stage must copy every vector exactly once");
}

void verify_c1_virtual(unsigned width, unsigned outputs) {
    std::vector<std::uint8_t> weights(outputs * q8::row_bytes(width));
    std::uint32_t seed = 127U;
    const auto random = [&] { seed = seed * 1664525U + 1013904223U; return seed; };
    for (std::size_t offset = 0; offset < weights.size(); offset += c1::block_bytes) {
        weights[offset] = static_cast<std::uint8_t>(random() >> 24U);
        weights[offset + 1U] = static_cast<std::uint8_t>(0x2cU | (random() >> 31U));
        for (unsigned j = 2U; j < c1::block_bytes; ++j)
            weights[offset + j] = static_cast<std::uint8_t>(random() >> 24U);
    }
    std::vector<float> input(width);
    for (auto& x : input) {
        const auto v = random();
        x = std::bit_cast<float>((v & 0x80000000U) | (0x34000000U + (v & 0x07ffffffU)));
    }
    const auto require_bits = [&](unsigned out, const Leaves& leaves) {
        if (std::bit_cast<std::uint32_t>(reduce(leaves)) !=
            std::bit_cast<std::uint32_t>(per_row(weights.data(), out, input)))
            throw std::runtime_error("C1 GEMV changed the virtual-256 result");
    };

    if (outputs == 1U) {
        Leaves partial{};
        std::array<unsigned, c1::group_features> writes{};
        for (unsigned wave = 0; wave < c1::split_waves; ++wave)
            for (unsigned lane = 0; lane < c1::lanes; ++lane)
                for (unsigned local = 0; local < c1::split_leaves; ++local) {
                    const unsigned leaf = lane * c1::leaves + c1::split_leaf(wave, local);
                    ++writes.at(leaf);
                    for (unsigned k = leaf; k < width; k += c1::group_features)
                        partial[leaf] = std::fma(input[k], q8::value(weights.data(), width, 0U, k), partial[leaf]);
                }
        for (const auto count : writes)
            if (count != 1U) throw std::runtime_error("split K changed leaf ownership");
        require_bits(0U, partial);
        return;
    }

    constexpr unsigned waves = 4U;
    std::vector<unsigned> writes(outputs);
    for (unsigned block = 0; block < c1::blocks_for(outputs, waves * c1::rows_per_wave); ++block)
        for (unsigned wave = 0; wave < waves; ++wave) {
            const auto first = c1::output_row(block, waves, wave);
            for (unsigned r = 0; r < c1::rows_per_wave && first + r < outputs; ++r) {
                const auto out = static_cast<unsigned>(first + r);
                ++writes.at(out);
                Leaves partial{};
                for (unsigned k = 0; k < width; k += c1::leaves) {
                    const auto* row = weights.data() + out * q8::row_bytes(width);
                    const auto* group = row + k / c1::group_features * c1::group_bytes;
                    const auto feature = k % c1::group_features;
                    const auto packed = host_load<8U>(group, feature);
                    const auto lo = host_load<4U>(group, feature);
                    const auto hi = host_load<4U>(group, feature + 4U);
                    const auto* scale_bytes = group + feature / c1::block_features * c1::block_bytes;
                    const float scale = strix::core::onfly::f16_bits_to_f32(
                        static_cast<std::uint16_t>(scale_bytes[0] | (scale_bytes[1] << 8U)));
                    for (unsigned leaf = 0; leaf < c1::leaves; ++leaf) {
                        const float coefficient = scale * static_cast<float>(packed.code(leaf));
                        if (std::bit_cast<std::uint32_t>(coefficient) !=
                                std::bit_cast<std::uint32_t>(q8::value(weights.data(), width, out, k + leaf)) ||
                            packed.code(leaf) != (leaf < 4U ? lo.code(leaf) : hi.code(leaf - 4U)))
                            throw std::runtime_error("wide Q8 window decoded a different coefficient");
                        auto& sum = partial[feature + leaf];
                        sum = std::fma(input[k + leaf], coefficient, sum);
                    }
                }
                require_bits(out, partial);
            }
        }
    for (const auto count : writes)
        if (count != 1U) throw std::runtime_error("paired GEMV must write each output exactly once");
}

template <unsigned Rows>
unsigned verify(unsigned outputs, std::uint32_t seed) {
    static_assert(ShortQ8::row_count(Rows) && ShortQ8::width == 512U);
    const auto random = [&] { seed = seed * 1664525U + 1013904223U; return seed; };
    constexpr std::array<std::uint16_t, 9> scales{0, 0x8000, 1, 0x8001, 0x0400, 0x3021, 0x496b, 0xad93, 0x3587};
    std::vector<std::uint8_t> weights(outputs * q8::row_bytes(ShortQ8::width));
    for (std::size_t block = 0; block < weights.size(); block += q8::kBlockBytes) {
        const auto scale = scales[(block / q8::kBlockBytes) % scales.size()];
        weights[block] = static_cast<std::uint8_t>(scale & 0xffU);
        weights[block + 1U] = static_cast<std::uint8_t>(scale >> 8U);
        for (unsigned i = 0; i < q8::kBlock; ++i) weights[block + 2U + i] = static_cast<std::uint8_t>(random() >> 24U);
    }
    std::array<Row, Rows> input{};
    std::array<float, Rows> gate{};
    for (unsigned r = 0; r < Rows; ++r) {
        gate[r] = r == 1U ? -0.0F : (0.25F - static_cast<float>(r) * 0.125F);
        for (unsigned k = 0; k < input[r].size(); ++k) {
            const auto v = random();
            input[r][k] = std::bit_cast<float>((v & 0x80000000U) | (0x34000000U + (v & 0x07ffffffU)));
            if (k % 17U == 0U) input[r][k] = std::bit_cast<float>(v & 0x8007ffffU);
        }
    }

    unsigned wrong_order = 0;
    for (unsigned out = 0; out < outputs; ++out) {
        std::array<Leaves, Rows> partial{};
        unsigned decoded = 0;
        for (unsigned lane = 0; lane < ShortQ8::lanes; ++lane) {
            const unsigned base = lane * ShortQ8::leaves;
            float coefficient[ShortQ8::chunks][ShortQ8::leaves];
            for (unsigned chunk = 0; chunk < ShortQ8::chunks; ++chunk)
                for (unsigned leaf = 0; leaf < ShortQ8::leaves; ++leaf) {
                    coefficient[chunk][leaf] = q8::value(weights.data(), ShortQ8::width, out, base + chunk * ShortQ8::chunk + leaf);
                    ++decoded;
                }
            for (unsigned first = 0; first < Rows; first += ShortQ8::row_batch)
                for (unsigned r = first; r < Rows && r < first + ShortQ8::row_batch; ++r) {
                    float activation[ShortQ8::chunks][ShortQ8::leaves];
                    for (unsigned chunk = 0; chunk < ShortQ8::chunks; ++chunk)
                        for (unsigned leaf = 0; leaf < ShortQ8::leaves; ++leaf)
                            activation[chunk][leaf] = input[r][base + chunk * ShortQ8::chunk + leaf];
                    ShortQ8::accumulate(partial[r].data() + base, coefficient, activation,
                        [](float& acc, float c, float x) { acc = std::fma(x, c, acc); });
                }
        }
        if (decoded != ShortQ8::width) throw std::runtime_error("expected one weight sweep per output");
        for (unsigned r = 0; r < Rows; ++r) {
            const float expected = per_row(weights.data(), out, input[r]), actual = reduce(partial[r]);
            const auto bits = std::bit_cast<std::uint32_t>(expected);
            if (std::bit_cast<std::uint32_t>(actual) != bits ||
                bf16::float_to_bf16(gate[r] * actual) != bf16::float_to_bf16(gate[r] * expected))
                throw std::runtime_error("short Q8 rows differ from independent virtual-256 reference");
            if (std::bit_cast<std::uint32_t>(per_row(weights.data(), out, input[r], true)) != bits) ++wrong_order;
        }
    }
    return wrong_order;
}
} // namespace

int main() try {
    static_assert(!ShortQ8::row_count(0) && !ShortQ8::row_count(3) && !ShortQ8::row_count(16));
    unsigned wrong_order = 0;
    for (const auto outputs : {1U, 7U, 33U, 2048U}) {
        wrong_order += verify<1>(outputs, 17U);
        wrong_order += verify<2>(outputs, 79U);
        wrong_order += verify<4>(outputs, 97U);
        wrong_order += verify<8>(outputs, 137U);
    }
    if (!wrong_order) throw std::runtime_error("reversed K chunks did not change any FP32 bits");
    verify_c1_geometry();
    for (const auto width : {512U, 2048U})
        for (const auto outputs : {1U, 3U, 8U, 33U})
            verify_c1_virtual(width, outputs);
    std::cout << "Short Q8 R1/R2/R4/R8: FP32 and gated BF16 match bitwise; reversed chunks change "
              << wrong_order << " FP32 outputs\n";
    std::cout << "C1 Q8: code windows, HC stage coverage, paired rows and split leaves pass\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
