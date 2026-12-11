// Host model of the CUDA W6 (q6p32) row-weight arithmetic, both scale policies, against an FP64 reference.
//   pre  (EXACT contract, default): B = bf16(scale * code) per weight, FP32 MMA accumulation.
//   post (FAST/TURBO candidate):    B = code (exact in BF16), FP32 group partial, acc = fma(scale, partial, acc).
// Checks: post is at least as close to FP64 as pre (max and mean |err|), and the pre model reproduces the
// kernel's per-weight bf16(scale * code) bit for bit through q6p::tile_code on packed q6p32 bytes.
#include "strix/q6p_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

float bf16_round(float x) {  // RNE to BF16, finite inputs (same as cvt.rn.bf16x2.f32)
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFU + ((u >> 16U) & 1U)) & 0xFFFF0000U;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

float f16_to_f32(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m | 1024), e - 25);
    return (h & 0x8000U) ? -v : v;
}

// One q6p32 block (32 weights) packed as in q6p_registry.hpp, chunk of 256 (8 blocks) per row.
struct Row {
    std::vector<std::uint8_t> bytes;
    std::vector<int> codes;
    std::vector<std::uint16_t> scales;
};

Row make_row(std::mt19937& rng, unsigned k) {
    Row row{std::vector<std::uint8_t>(strix::q6p::q6p32_bytes(1, k), 0U), std::vector<int>(k), {}};
    std::uniform_int_distribution<int> code(-32, 31);
    std::uniform_int_distribution<int> mant(0, 1023), expo(3, 12);  // d in about [2^-12, 2^-3]
    for (auto& c : row.codes) c = code(rng);
    for (unsigned b = 0; b < k / 32U; ++b) {
        const auto h = static_cast<std::uint16_t>((expo(rng) << 10) | mant(rng) | (rng() & 1U ? 0x8000U : 0U));
        row.scales.push_back(h);
        const auto off = strix::q6p::block_offsets(k, b);
        std::memcpy(&row.bytes[off.d], &h, 2);
        for (unsigned e = 0; e < 32; ++e) {
            const unsigned c = static_cast<unsigned>(row.codes[b * 32U + e] + 32);
            const unsigned kk = e / 8U, i = e % 8U;  // qs byte 4kk + (i % 4): lo nibble i < 4, hi nibble i >= 4
            row.bytes[off.qs + 4U * kk + (i % 4U)] |= static_cast<std::uint8_t>((c & 15U) << (i < 4U ? 0U : 4U));
            const unsigned j = e / 16U, f = (e % 16U) / 4U, ii = e % 4U;
            row.bytes[off.qh + 4U * j + ii] |= static_cast<std::uint8_t>((c >> 4U) << (2U * f));
        }
    }
    return row;
}

std::uint32_t word(const std::uint8_t* p) {
    std::uint32_t w;
    std::memcpy(&w, p, 4);
    return w;
}

// Code of element e through the kernel's fragment decode (Group6Pair::bf16 / codes addressing).
int kernel_code(const Row& row, unsigned k, unsigned e) {
    const auto off = strix::q6p::block_offsets(k, e / 32U);
    const unsigned pair = e % 32U, half = pair / 16U, in = pair % 16U;
    return strix::q6p::tile_code(word(&row.bytes[off.qs + half * 8U + (in / 8U) * 4U]),
                                 word(&row.bytes[off.qh + half * 4U]), in);
}

int failures = 0;
void require(bool pass, const char* what) {
    if (!pass) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261205U);
    std::normal_distribution<float> act(0.0F, 1.0F);
    double pre_max = 0, post_max = 0, pre_sum = 0, post_sum = 0;
    unsigned cells = 0, post_worse = 0;
    bool decode_ok = true;
    for (unsigned k : {256U, 1024U, 4096U}) {
        for (unsigned trial = 0; trial < 200; ++trial) {
            const Row row = make_row(rng, k);
            std::vector<float> a(k);
            for (auto& x : a) x = bf16_round(act(rng));  // A is BF16 in the MMA
            float pre = 0.0F, post = 0.0F;
            double ref = 0.0;
            for (unsigned g = 0; g < k / 32U; ++g) {
                const float d = f16_to_f32(row.scales[g]);
                float part = 0.0F;
                for (unsigned e = g * 32U; e < g * 32U + 32U; ++e) {
                    const int c = kernel_code(row, k, e);
                    decode_ok = decode_ok && c == row.codes[e];
                    const float w = bf16_round(d * static_cast<float>(c));  // EXACT contract weight
                    pre += a[e] * w;     // products of two BF16 are exact in FP32
                    part += a[e] * static_cast<float>(c);
                    ref += static_cast<double>(a[e]) * static_cast<double>(d) * c;
                }
                post = std::fma(d, part, post);
            }
            const double ep = std::fabs(pre - ref), eq = std::fabs(post - ref);
            pre_max = std::fmax(pre_max, ep);
            post_max = std::fmax(post_max, eq);
            pre_sum += ep;
            post_sum += eq;
            post_worse += eq > ep;
            ++cells;
        }
    }
    require(decode_ok, "packed q6p32 decode matches the source codes");
    require(post_max <= pre_max, "post-scale max |err| <= pre-scale max |err|");
    require(post_sum <= pre_sum, "post-scale mean |err| <= pre-scale mean |err|");
    // Default bit identity: the pre policy weight is bf16(d * code) for every representable (d, code).
    bool exact = true;
    for (unsigned h = 0; h < 0x7C00U; h += 7U)
        for (int c = -32; c < 32; ++c) {
            const float d = f16_to_f32(static_cast<std::uint16_t>(h));
            const float w = bf16_round(d * static_cast<float>(c));
            exact = exact && w == bf16_round(static_cast<float>(static_cast<double>(d) * c));
        }
    require(exact, "pre policy weight equals bf16(scale * code)");
    // Post-scale perm8 unpack (w6_post_scale_dot): lane t, MMA step j, B word w reads elements 8t + 4j + 2w + {0,1}
    // from qs word t and qh word t / 2, then BF16 0x43uu - 160. Must equal the packed source codes.
    bool magic = true;
    for (unsigned trial = 0; trial < 200; ++trial) {
        const unsigned k = 512U;
        const Row row = make_row(rng, k);
        for (unsigned g = 0; g < k / 32U; ++g) {
            const auto off = strix::q6p::block_offsets(k, g);
            for (unsigned t = 0; t < 4; ++t) {
                const auto qs = word(&row.bytes[off.qs + 4U * t]), qh = word(&row.bytes[off.qh + 4U * (t / 2U)]);
                for (unsigned j = 0; j < 2; ++j)
                    for (unsigned w = 0; w < 2; ++w) {
                        const unsigned f = 2U * (t % 2U) + j;
                        const auto u = ((qs >> (16U * w + 4U * j)) & 0x0F0FU) | (((qh >> (16U * w + 2U * f)) & 0x0303U) << 4U);
                        for (unsigned e = 0; e < 2; ++e) {
                            const auto bits = static_cast<std::uint32_t>(0x4300U | ((u >> (8U * e)) & 0xFFU)) << 16U;
                            float biased;
                            std::memcpy(&biased, &bits, 4);
                            const float value = bf16_round(biased - 160.0F);
                            const unsigned element = g * 32U + 8U * t + 4U * j + 2U * w + e;
                            magic = magic && value == static_cast<float>(row.codes[element]);
                        }
                    }
            }
        }
    }
    require(magic, "post perm8 magic-number unpack equals the packed codes");
    std::printf("cells=%u pre max=%.3e mean=%.3e | post max=%.3e mean=%.3e | post worse in %u cells\n", cells, pre_max,
                pre_sum / cells, post_max, post_sum / cells, post_worse);
    return failures == 0 ? 0 : 1;
}
