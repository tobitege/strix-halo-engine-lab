// Host check of the batched KDA row-update tree (src/glm/kernels/glm_tree.hpp tree128_w0_cols, used by
// src/glm/spec/glm_spec_dev.hip kda_row_update tree 2):
//   1. tree128_cols_sum (the schedule the kernel uses) gives every one of the 32 sums to exactly one (group, step);
//   2. the lane schedule of one group (levels 64 / 32 from memory, then shuffle-down 16 .. 1 with out-of-range lanes
//      reading their own value) returns, bitwise, the halving tree lds_tree<128> of each sum (tree 1, the host
//      tree_sum), on random terms including signed zeros, subnormals, infinities and NaN.
#include "glm/kernels/glm_tree_cols.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::uint32_t bits(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// lds_tree<128>: s[l] = s[l] + s[l + h], h = 64 .. 1.
float halving(const float* a) {
    std::array<float, 128> s{};
    for (unsigned l = 0; l < 128; ++l) s[l] = a[l];
    for (unsigned h = 64; h > 0; h >>= 1U)
        for (unsigned l = 0; l < h; ++l) s[l] = s[l] + s[l + h];
    return s[0];
}

// One 32-lane group of tree128_w0_cols for one sum.
float group_lanes(const float* a) {
    std::array<float, 32> x{};
    for (unsigned l = 0; l < 32; ++l) x[l] = (a[l] + a[l + 64]) + (a[l + 32] + a[l + 96]);
    for (unsigned h = 16; h > 0; h >>= 1U) {
        std::array<float, 32> o{};
        for (unsigned l = 0; l < 32; ++l) o[l] = l + h < 32 ? x[l + h] : x[l];  // __shfl_down, width 32
        for (unsigned l = 0; l < 32; ++l) x[l] = x[l] + o[l];
    }
    return x[0];
}

float draw(std::mt19937& g) {
    std::uniform_int_distribution<int> kind(0, 31);
    std::uniform_real_distribution<float> v(-4.0F, 4.0F);
    switch (kind(g)) {
        case 0: return 0.0F;
        case 1: return -0.0F;
        case 2: return std::numeric_limits<float>::denorm_min() * static_cast<float>(1 + (g() % 1000));
        case 3: return (g() & 1U) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
        case 4: return std::numeric_limits<float>::quiet_NaN();
        default: return std::ldexp(v(g), static_cast<int>(g() % 40) - 20);
    }
}

}  // namespace

int main() {
    using strix::glm::detail::tree128_cols_sum;
    {
        std::array<int, 32> owner{};
        bool in_range = true;
        for (unsigned g = 0; g < 4; ++g)
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned c = tree128_cols_sum(g, j, 32);
                if (c >= 32) in_range = false;
                else ++owner[c];
            }
        bool once = true;
        for (int n : owner) once = once && n == 1;
        check(in_range && once, "tree128_cols_sum: 4 groups x 8 steps cover the 32 sums exactly once");
    }
    std::mt19937 gen(20261130U);
    unsigned equal = 0, total = 0, specials = 0;
    for (unsigned it = 0; it < 4000; ++it) {
        std::array<float, 32 * 128> a{};
        const bool clean = it % 2 == 0;  // half the rows finite only (the kernel's normal case)
        for (float& v : a) {
            v = draw(gen);
            if (clean && !std::isfinite(v)) v = 1.0F;
        }
        for (unsigned g = 0; g < 4; ++g)
            for (unsigned j = 0; j < 8; ++j) {
                const float* s = a.data() + tree128_cols_sum(g, j, 32) * 128U;
                const float r1 = halving(s), r2 = group_lanes(s);
                ++total;
                if (std::isnan(r1) && std::isnan(r2)) {
                    ++specials;
                    ++equal;
                } else if (bits(r1) == bits(r2)) {
                    ++equal;
                }
            }
    }
    check(equal == total, "group lane schedule == halving tree bitwise (NaN as NaN) on 128000 sums");
    check(specials > 0, "the draw exercised non-finite sums");
    std::printf("glm tree cols: %u/%u sums equal (%u NaN), %s\n", equal, total, specials, g_fail ? "FAILED" : "all checks passed");
    return g_fail ? 1 : 0;
}
