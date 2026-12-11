#pragma once

#include <array>
#include <cstddef>
#include <cmath>

#if defined(__HIPCC__)
#define STRIX_MOE_CODE_HD __host__ __device__
#else
#define STRIX_MOE_CODE_HD
#endif

namespace strix::moe_core::kquant_code {

struct Affine {
    float scale;
    float bias;
};

STRIX_MOE_CODE_HD constexpr Affine affine(float d, float dm, unsigned scale, unsigned minimum) {
    return {d * static_cast<float>(scale), -(dm * static_cast<float>(minimum))};
}

STRIX_MOE_CODE_HD inline float fold_affine(float prior, Affine coeff, float dot, float sum) {
    return ::fmaf(coeff.bias, sum, ::fmaf(coeff.scale, dot, prior));
}

STRIX_MOE_CODE_HD constexpr float q6_scale(float d, int scale) {
    // The existing packed decoder supplies 4*(q-32) as a signed byte.
    return d * static_cast<float>(scale) * 0.25F;
}

// Model each b128 access as phases of eight lanes. Native phase grouping
// and scalar coefficient loads are checked separately in the device census.
struct LdsCensus {
    unsigned reads;
    unsigned gate_writes;
    unsigned down_writes;
    unsigned code_writes;
};

constexpr unsigned ways(const std::array<unsigned, 8>& slots) {
    std::array<unsigned, 8> groups{};
    unsigned peak = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        bool duplicate = false;
        for (std::size_t j = 0; j < i; ++j) duplicate = duplicate || slots[i] == slots[j];
        if (duplicate) continue;
        const unsigned distinct = ++groups[slots[i] % 8U];
        if (distinct > peak) peak = distinct;
    }
    return peak;
}

constexpr LdsCensus panel_lds_census(unsigned pitch_slots, bool swizzle) {
    const auto slot = [=](unsigned row, unsigned part) {
        return pitch_slots * row + (part ^ (swizzle ? (row / 4U) % 2U : 0U));
    };
    LdsCensus census{};
    for (unsigned group = 0; group < 4U; ++group) {
        for (unsigned part = 0; part < 4U; ++part) {
            std::array<unsigned, 8> read{}, gate{}, down{}, code{};
            for (unsigned lane = 0; lane < 8U; ++lane) {
                read[lane] = slot(8U * group + lane, part);
                gate[lane] = slot(2U * group + lane / 4U, lane % 4U);
                down[lane] = slot(4U * group + lane / 2U, 2U * (lane % 2U) + part % 2U);
                code[lane] = read[lane];
            }
            const auto peak = [](unsigned a, unsigned b) { return a > b ? a : b; };
            census.reads = peak(census.reads, ways(read));
            census.gate_writes = peak(census.gate_writes, ways(gate));
            census.down_writes = peak(census.down_writes, ways(down));
            census.code_writes = peak(census.code_writes, ways(code));
        }
    }
    return census;
}

} // namespace strix::moe_core::kquant_code

#undef STRIX_MOE_CODE_HD
