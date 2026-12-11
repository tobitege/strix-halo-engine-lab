#include "attn_core/q4_kv_prelude.hpp"
#include "core/hadamard_reference.hpp"

#include <array>
#include <cmath>
#include <cstdlib>

namespace {
namespace q4 = strix::attn_core::q4_kv;

bool verify() {
    for (const unsigned width : {64U, 128U, 256U, 512U}) {
        std::array<float, 512> values{};
        const auto row = std::span(values).first(width);
        for (unsigned i = 0; i < width; ++i)
            row[i] = static_cast<float>(static_cast<int>(i * 11U % 17U) - 8) * 0.125F;
        const auto original = values;
        strix::core::hadamard_reference(row);
        strix::core::hadamard_reference(row);
        for (unsigned i = 0; i < width; ++i)
            if (std::fabs(row[i] - original[i]) > 0x1p-19F) return false;
    }
    q4::Block block{};
    block.scale = strix::numeric::f16_bits::f32_to_f16_bits(-1.0F);
    for (unsigned i = 0; i < q4::group / 2U; ++i) {
        const auto low = q4::code(7.0F, 8.0F);
        const auto high = q4::code(-6.0F, 8.0F);
        block.codes[i] = static_cast<std::uint8_t>(low | (high << 4U));
        if (q4::decode(block, i) != 7.0F || q4::decode(block, i + q4::group / 2U) != -6.0F) return false;
    }
    if (q4::signed_peak(-8.0F, 8.0F) != 8.0F || q4::code(0.0F, 0.0F) != 8U ||
        q4::code(0x1p-60F, 0x1p-60F) != 0U)
        return false;
    std::array<float, 512> src{}, out{};
    q4::Args args{};
    unsigned failure = 0;
    args.failure = &failure;
    args.rows = 1;
    args.width = 256;
    args.epsilon = 1e-6F;
    args.plane[0] = {src.data(), nullptr, out.data(), nullptr, 1U, args.width, false};
    if (!q4::valid(args, false) || !q4::valid(args, true)) return false;
    args.plane[1] = {src.data(), nullptr, nullptr, &block, 1U, args.width, false};
    if (!q4::valid(args, false) || q4::valid(args, true)) return false;
    args.plane[0].rope = true;
    return !q4::valid(args, false);
}
}

int main() { return verify() ? EXIT_SUCCESS : EXIT_FAILURE; }
