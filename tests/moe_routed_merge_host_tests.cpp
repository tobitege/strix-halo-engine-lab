// Host checks of the routed MoE merge contract (include/strix/moe_routed_merge.hpp) that the fused HC inject prologue
// (src/core/lowprec_hip/hc_inject_norm.inc) shares with the K-quant prompt merge: the BF16 rule against the literal
// kernel expression over every exponent class, the loop-interchange identity (per-element FMA chains visited k-major or
// element-major give the same bits), the zeroing forms and the fused admission rule.
#include "strix/moe_routed_merge.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mm = strix::moe_merge;
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
// The K-quant prompt merge's BF16 expression, copied literally.
std::uint32_t literal_bf16(float x) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7f800000U) == 0x7f800000U) return (u >> 16U) | ((u & 0xffffU) ? 0x40U : 0U);
    return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
}

void bf16_rule() {
    // Every upper half with low halves at the rounding boundaries, plus a random sweep.
    constexpr std::uint32_t lows[] = {0x0000U, 0x0001U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU};
    std::size_t checked = 0;
    for (std::uint32_t hi = 0; hi < 0x10000U; ++hi)
        for (const auto lo : lows) {
            const std::uint32_t u = (hi << 16U) | lo;
            require(mm::merge_bf16_bits(u) == literal_bf16(std::bit_cast<float>(u)), "BF16 rule differs at " + std::to_string(u));
            ++checked;
        }
    std::mt19937 rng(17U);
    for (unsigned i = 0; i < 1000000U; ++i, ++checked) {
        const std::uint32_t u = static_cast<std::uint32_t>(rng());
        require(mm::merge_bf16_bits(u) == literal_bf16(std::bit_cast<float>(u)), "BF16 rule differs (random)");
    }
    // NaN never becomes an infinity; ties go to even; the largest finite rounds up to infinity as the kernel does.
    require(mm::merge_bf16_bits(0x7f800001U) == 0x7fc0U, "signalling NaN payload");
    require(mm::merge_bf16_bits(0x7f800000U) == 0x7f80U, "infinity");
    require(mm::merge_bf16_bits(0x3f808000U) == 0x3f80U && mm::merge_bf16_bits(0x3f818000U) == 0x3f82U, "ties to even");
    require(mm::merge_bf16_bits(0x7f7fffffU) == 0x7f80U, "overflow rounds to infinity");
    std::cout << "BF16 rule == K-quant merge expression: " << checked << " values\n";
}

// The standalone merge runs k innermost per element pair; the fused prologue runs k outermost over an 8-element packet.
// Each element's chain is the same sequence of FMAs, so the sums are bitwise equal (including NaN payloads).
void loop_interchange() {
    std::mt19937 rng(23U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (const unsigned top_k : {1U, 2U, 6U, 8U, 10U}) {
        constexpr unsigned hidden = 256U;
        std::vector<float> slots(static_cast<std::size_t>(top_k) * hidden), weights(top_k);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i] = normal(rng) * (i % 13U == 0U ? 6.0e4F : 1.0F);
            if (i % 997U == 5U) slots[i] = std::bit_cast<float>(0x7fc00123U);
        }
        for (auto& w : weights) w = std::abs(normal(rng));
        std::vector<float> element_major(hidden), k_major(hidden, 0.0F);
        for (unsigned c = 0; c < hidden; ++c) {
            float a = 0.0F;
            for (unsigned k = 0; k < top_k; ++k) a = std::fma(weights[k], slots[k * hidden + c], a);
            element_major[c] = a;
        }
        for (unsigned packet = 0; packet < hidden; packet += 8U)
            for (unsigned k = 0; k < top_k; ++k)
                for (unsigned j = 0; j < 8U; ++j)
                    k_major[packet + j] = std::fma(weights[k], slots[k * hidden + packet + j], k_major[packet + j]);
        for (unsigned c = 0; c < hidden; ++c)
            require(std::bit_cast<std::uint32_t>(element_major[c]) == std::bit_cast<std::uint32_t>(k_major[c]),
                "loop interchange changed a merged value");
    }
    std::cout << "merge loop interchange: bitwise\n";
}

void forms_and_admission() {
    require(!mm::zeroing_form(false, false) && mm::zeroing_form(true, false) && mm::zeroing_form(false, true) &&
            mm::zeroing_form(true, true), "zeroing forms");
    // H32 checkpoint with BF16 route slots: the standalone merge<true, uint16_t> applies exactly the zeroing rules of
    // merge<false, uint16_t>, so the fused hook routes it to the BF16 form.
    require(mm::zeroing_form(true, true) == mm::zeroing_form(false, true), "H32 + BF16 slots is the BF16 zeroing form");
    require(mm::projection_nonfinite == 8U && mm::status_words_per_row == 64U, "status layout");
    require(mm::fused_inject_admitted(4096U, 4096U, 8U, 2048U), "full pass admitted");
    require(mm::fused_inject_admitted(4096U, 17U, 8U, 2560U), "partial rows admitted");
    require(!mm::fused_inject_admitted(2048U, 4096U, 8U, 2048U), "rows beyond the pass rejected");
    require(!mm::fused_inject_admitted(4096U, 4096U, 0U, 2048U), "top_k 0 rejected");
    require(!mm::fused_inject_admitted(4096U, 4096U, 8U, 2000U), "hidden not a multiple of 256 rejected");
    require(!mm::fused_inject_admitted(4096U, 0U, 8U, 2048U), "empty inject rejected");
    std::cout << "merge forms and fused admission: ok\n";
}
}  // namespace

int main() try {
    bf16_rule();
    loop_interchange();
    forms_and_admission();
    std::cout << "strix-moe-routed-merge-host-tests: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
