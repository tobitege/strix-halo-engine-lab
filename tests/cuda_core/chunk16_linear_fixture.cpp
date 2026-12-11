#include "gemma4/contracts/g4_identity.hpp"
#include "strix/cuda_core/chunk16_linear.hpp"
#include "strix/device/cuda_enumerator.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cc = strix::cuda_core;
using Format = cc::Chunk16Weight;

namespace {

void store16(std::uint8_t* dst, std::uint16_t value) {
    dst[0] = static_cast<std::uint8_t>(value);
    dst[1] = static_cast<std::uint8_t>(value >> 8U);
}

void test(Format format, unsigned inputs, std::size_t bytes) {
    constexpr unsigned outputs = 7;
    const auto stride = bytes + 3U;
    std::vector<std::uint8_t> weight(stride * outputs);
    for (std::size_t i = 0; i < weight.size(); ++i)
        weight[i] = static_cast<std::uint8_t>((i * 41U + (i >> 3U) * 29U) & 255U);
    for (unsigned n = 0; n < outputs; ++n) {
        auto* row = weight.data() + n * stride;
        if (format == Format::f32 || format == Format::bf16) {
            const auto step = format == Format::f32 ? 4U : 2U;
            for (unsigned i = 0; i < inputs; ++i) {
                const auto v = static_cast<float>(static_cast<int>((n + i * 3U) % 63U) - 31) * 0.03125F;
                const auto bits = std::bit_cast<std::uint32_t>(v);
                if (step == 4U) store16(row + i * step, static_cast<std::uint16_t>(bits));
                store16(row + i * step + step - 2U, static_cast<std::uint16_t>(bits >> 16U));
            }
        } else {
            const auto block = format == Format::q8_0 ? 34U : format == Format::q4_k ? 144U : 210U;
            for (std::size_t offset = 0; offset < bytes; offset += block) {
                auto* part = row + offset;
                if (format == Format::q8_0) store16(part, 0x8001U);
                if (format == Format::q4_k) {
                    store16(part, 0x27ffU);
                    store16(part + 2, 0x0bffU);
                }
                if (format == Format::q6_k) store16(part + 208, 0x8223U);
            }
        }
    }

    const auto decode = [&](unsigned n, unsigned i) {
        using namespace strix::gemma4;
        const auto* row = weight.data() + n * stride;
        switch (format) {
        case Format::f32: return std::bit_cast<float>(load16(row + 4U * i) |
            (std::uint32_t(load16(row + 4U * i + 2U)) << 16U));
        case Format::bf16: return bf16_value(load16(row + 2U * i));
        case Format::q8_0: return q8_0_value(row + i / 32U * 34U, i % 32U);
        case Format::q4_k: return q4_k_value(row + i / 256U * 144U, i % 256U);
        case Format::q6_k: return q6_k_value(row + i / 256U * 210U, i % 256U);
        default: break;
        }
        throw std::logic_error("bad projection fixture format");
    };

    cc::Chunk16Linear cuda;
    const cc::Chunk16Matrix matrix{weight.data(), inputs, outputs, stride, format};
    std::array<float, outputs> same_lane{};
    for (const auto width : {1U, 4U, 8U}) {
        std::vector<float> x(width * inputs), y(width * outputs);
        for (unsigned row = 0; row < width; ++row)
            for (unsigned i = 0; i < inputs; ++i)
                x[row * inputs + i] = static_cast<float>(static_cast<int>((i * 7U + (width - 1U - row) * 53U) % 137U) - 68)
                    * 0.0078125F;
        cuda.project(matrix, width, x, y);
        const auto equal = [](float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); };
        for (unsigned row = 0; row < width; ++row)
            for (unsigned n = 0; n < outputs; ++n) {
                const float ref = strix::gemma4::chunk16_dot(
                    [&](unsigned i) { return decode(n, i); }, x.data() + row * inputs, inputs);
                if (!equal(ref, y[row * outputs + n])) throw std::runtime_error("CUDA and host score bytes differ");
            }
        const auto last = y.data() + (width - 1U) * outputs;
        for (unsigned n = 0; n < outputs; ++n) {
            if (width == 1U) same_lane[n] = last[n];
            else if (!equal(same_lane[n], last[n])) throw std::runtime_error("CUDA lane changed with physical width");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        (void)strix::device::bind_cuda_main(argc, argv);
        test(Format::f32, 529, 529 * 4);
        test(Format::bf16, 529, 529 * 2);
        test(Format::q8_0, 544, 17 * 34);
        test(Format::q4_k, 768, 3 * 144);
        test(Format::q6_k, 768, 3 * 210);
        std::cout << "CUDA_CHUNK16 widths=1,4,8 formats=5 host_bitwise=yes lane_bitwise=yes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
