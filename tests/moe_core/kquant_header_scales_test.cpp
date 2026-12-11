#include "moe_core/kquant_header_scales.hpp"
#include "strix/hc_parallel_projection_oracle.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>

int main() {
    using strix::hc_parallel_projection_oracle::half_to_float;
    strix::moe_core::KQuantHeaderScales scales;
    unsigned conversions = 0;
    const auto widen = [&](std::uint16_t bits) {
        ++conversions;
        return half_to_float(bits);
    };
    const auto bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
    // Exercise every encoding in each half, including signed zero, subnormals,
    // infinities and NaNs, with a different header at every K256 boundary.
    for (std::uint32_t lo = 0; lo < 65536U; ++lo) {
        const auto hi = lo ^ 0xa53cU;
        const auto header = lo | (hi << 16U);
        for (unsigned phase = 0; phase < 4U; ++phase) {
            scales.refresh(phase, header, widen);
            if (bits(scales.d) != bits(half_to_float(static_cast<std::uint16_t>(lo))) ||
                bits(scales.dm) != bits(half_to_float(static_cast<std::uint16_t>(hi))) ||
                conversions != 2U * (lo + 1U)) {
                std::fprintf(stderr, "K256 header scale mismatch at lo=%u phase=%u calls=%u\n",
                    static_cast<unsigned>(lo), phase, conversions);
                return 1;
            }
        }
    }
    std::printf("K256_SCALE_REUSE_HOST encodings=65536 phases=4 conversions=%u PASS\n", conversions);
}
