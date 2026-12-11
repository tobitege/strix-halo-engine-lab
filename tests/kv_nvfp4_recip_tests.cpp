// Reciprocal-scale NVFP4 K/V group codec (strix/attn/nvfp4_group_codec.hpp encode_4o6, kv-nvfp4-g16-paged16-mae-v2)
// against an independent scalar reference of the same rule (four-over-six candidates, x * (1 / s), pairwise error
// tree). Also reports how often the mae-v1 writer's pick (x / s, amax / 6) differs on the same groups.
#include "strix/attn/nvfp4_group_codec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// Reference E4M3 (RNE over the finite codes, saturating to 448).
float ref_e4m3_value(unsigned c) {
    const unsigned e = (c >> 3U) & 15U, m = c & 7U;
    return e == 0U ? static_cast<float>(m) * std::ldexp(1.0F, -9) : (1.0F + static_cast<float>(m) / 8.0F) * std::ldexp(1.0F, static_cast<int>(e) - 7);
}
std::uint8_t ref_e4m3(float a) {  // a >= 0
    if (a >= 448.0F) return 0x7EU;
    unsigned best = 0U;
    for (unsigned c = 1U; c < 0x7FU; ++c) {
        const double d = std::fabs(double(ref_e4m3_value(c)) - a), b = std::fabs(double(ref_e4m3_value(best)) - a);
        if (d < b || (d == b && (c & 1U) == 0U)) best = c;
    }
    return static_cast<std::uint8_t>(best);
}
constexpr float kE2m1[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
std::uint8_t ref_e2m1(float x) {
    const std::uint8_t sign = std::signbit(x) ? 8U : 0U;
    const float a = std::fabs(x);
    unsigned best = 0U;
    for (unsigned c = 1U; c < 8U; ++c) {
        const float d = std::fabs(kE2m1[c] - a), b = std::fabs(kE2m1[best] - a);
        if (d < b || (d == b && (c & 1U) == 0U)) best = c;
    }
    return static_cast<std::uint8_t>(best | sign);
}
float ref_e2m1_value(std::uint8_t c) { return (c & 8U) ? -kE2m1[c & 7U] : kE2m1[c & 7U]; }

// _quantize_nvfp4_kv_tile for one group of 16.
std::uint8_t ref_group(const float* y, std::uint8_t* packed, bool& picked_four) {
    float bmax = 0.0F;
    for (int i = 0; i < 16; ++i) bmax = std::fmax(bmax, std::fabs(y[i]));
    const std::uint8_t c6 = ref_e4m3(std::fmin(bmax * (1.0F / 6.0F), 448.0F)), c4 = ref_e4m3(std::fmin(bmax * 0.25F, 448.0F));
    const float s6 = ref_e4m3_value(c6), s4 = ref_e4m3_value(c4);
    const float inv6 = s6 > 0.0F ? 1.0F / s6 : 0.0F, inv4 = s4 > 0.0F ? 1.0F / s4 : 0.0F;
    std::uint8_t q6[16], q4[16];
    float e6[16], e4[16];
    for (int i = 0; i < 16; ++i) {
        q6[i] = ref_e2m1(y[i] * inv6);
        q4[i] = ref_e2m1(y[i] * inv4);
        e6[i] = std::fabs(ref_e2m1_value(q6[i]) * s6 - y[i]);
        e4[i] = std::fabs(ref_e2m1_value(q4[i]) * s4 - y[i]);
    }
    for (int h = 8; h > 0; h /= 2)
        for (int i = 0; i < h; ++i) { e6[i] += e6[i + h]; e4[i] += e4[i + h]; }
    const bool four = e4[0] < e6[0];
    picked_four = four;
    for (int i = 0; i < 8; ++i)
        packed[i] = static_cast<std::uint8_t>((four ? q4[2 * i] : q6[2 * i]) | ((four ? q4[2 * i + 1] : q6[2 * i + 1]) << 4U));
    return four ? c4 : c6;
}

// The paged MAE writer's pick (src/attn_core/kv_pack_head.hpp pack_nvfp4_pair), host form.
bool mae_picks_four(const float* y, std::uint8_t* codes, std::uint8_t& scale) {
    namespace g = strix::attn::nvfp4_group;
    float m = 0.0F;
    for (int i = 0; i < 16; ++i) m = std::fmax(m, std::fabs(y[i]));
    const auto s = g::unpack_scales(g::pack_scales(g::scale_candidates(m)));
    float lo = 0.0F, hi = 0.0F;
    for (int i = 0; i < 16; i += 2) {
        const g::Pair p{y[i], y[i + 1]};
        lo += g::error(p, g::quantize(p, s.low), s.low);
        hi += g::error(p, g::quantize(p, s.high), s.high);
    }
    const auto bits = g::pack_scales(g::scale_candidates(m));
    for (int i = 0; i < 16; i += 2) codes[i / 2] = g::quantize({y[i], y[i + 1]}, hi < lo ? s.high : s.low);
    scale = static_cast<std::uint8_t>(hi < lo ? bits >> 8U : bits & 0xFFU);
    return hi < lo;
}

float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFU + ((u >> 16U) & 1U)) & 0xFFFF0000U;
    std::memcpy(&x, &u, 4);
    return x;
}

// The device writer's lane form (kv_pack_head.hpp pack_nvfp4_pair<Rule::reciprocal_scale>): eight lanes, one pair each, xor
// folds 4, 2, 1 in lockstep, then each lane picks; every lane must agree and the group bytes must equal encode_4o6.
bool lane_writer(const float* y, std::uint8_t* codes, std::uint8_t& scale) {
    namespace g = strix::attn::nvfp4_group;
    float amax = 0.0F;
    for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(y[i]));
    g::RecipLane lane[8];
    for (int i = 0; i < 8; ++i) lane[i] = g::recip_begin({y[2 * i], y[2 * i + 1]}, amax);
    for (int delta = 4; delta > 0; delta >>= 1) {
        g::RecipLane next[8];
        for (int i = 0; i < 8; ++i) {
            const auto& o = lane[i ^ delta];
            next[i] = lane[i];
            next[i].e6.low += o.e6.low;
            next[i].e6.high += o.e6.high;
            next[i].e4.low += o.e4.low;
            next[i].e4.high += o.e4.high;
        }
        for (int i = 0; i < 8; ++i) lane[i] = next[i];
    }
    bool agree = true;
    const auto first = g::recip_pick(lane[0]);
    for (int i = 0; i < 8; ++i) {
        const auto out = g::recip_pick(lane[i]);
        agree = agree && out.scale == first.scale;
        codes[i] = out.code;
    }
    scale = first.scale;
    return agree;
}

}  // namespace

int main() {
    namespace g = strix::attn::nvfp4_group;
    check(std::strcmp(g::kRecipIdentity, "kv-nvfp4-g16-paged16-mae-v2") == 0, "identity");
    std::mt19937 rng(20261205U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> spread(-6.0F, 4.5F);
    unsigned mae_bits = 0U;
    unsigned groups = 0U, four = 0U, mae_differs = 0U, mismatch = 0U, lane_mismatch = 0U;
    double ref_err = 0.0, six_err = 0.0;
    for (int t = 0; t < 200000; ++t) {
        float y[16];
        const float scale = std::exp2(spread(rng));  // spans the K (<= 22.6) and V (<= 11.3) ranges and below
        for (float& v : y) v = normal(rng) * scale * (t % 7 == 0 ? (normal(rng) > 1.5F ? 8.0F : 1.0F) : 1.0F);
        if (t % 2 == 0) for (float& v : y) v = bf16_round(v);
        if (t % 1009 == 0) for (float& v : y) v = 0.0F;
        std::uint8_t got[8], want[8];
        bool picked_four = false;
        const std::uint8_t gs = g::encode_4o6(y, got), ws = ref_group(y, want, picked_four);
        const bool same = gs == ws && std::memcmp(got, want, 8) == 0;
        if (!same && mismatch++ < 5) std::fprintf(stderr, "mismatch group %d scale %02x vs %02x\n", t, gs, ws);
        std::uint8_t lane_codes[8], lane_scale = 0U;
        const bool agree = lane_writer(y, lane_codes, lane_scale);
        if (!agree || lane_scale != gs || std::memcmp(lane_codes, got, 8) != 0) ++lane_mismatch;
        float back[16];
        g::decode_4o6(got, gs, back);
        float bmax = 0.0F;
        for (float v : y) bmax = std::fmax(bmax, std::fabs(v));
        const std::uint8_t c6 = ref_e4m3(std::fmin(bmax * (1.0F / 6.0F), 448.0F));
        four += picked_four ? 1U : 0U;
        std::uint8_t mae_codes[8], mae_scale = 0U;
        mae_differs += mae_picks_four(y, mae_codes, mae_scale) != picked_four ? 1U : 0U;
        mae_bits += (mae_scale != gs || std::memcmp(mae_codes, got, 8) != 0) ? 1U : 0U;
        for (int i = 0; i < 16; ++i) {
            ref_err += std::fabs(back[i] - y[i]);
            const float s = ref_e4m3_value(c6);
            const float inv = s > 0.0F ? 1.0F / s : 0.0F;
            six_err += std::fabs(ref_e2m1_value(ref_e2m1(y[i] * inv)) * s - y[i]);
        }
        ++groups;
    }
    check(mismatch == 0U, "encode_4o6 == scalar reference (codes + scale) on every group");
    check(lane_mismatch == 0U, "device lane writer (Rule::reciprocal_scale) == encode_4o6 bytes on every group");
    check(ref_err <= six_err, "four-over-six never loses to the plain /6 scale in total abs error");
    check(four > groups / 100U, "the /4 candidate is picked on a real share of groups");
    // Round trip of exactly representable groups.
    float exact[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F, 0.0F};
    std::uint8_t codes[8];
    const auto sc = g::encode_4o6(exact, codes);
    float back[16];
    g::decode_4o6(codes, sc, back);
    bool round_trip = true;
    for (int i = 0; i < 16; ++i) round_trip = round_trip && back[i] == exact[i];
    check(round_trip, "E2M1 grid with amax 6 round-trips exactly (scale 1)");
    std::printf("kv-nvfp4-recip: groups %u, /4 picked %u, mismatches vs reference %u, abs err 4o6 %.6g vs /6 only %.6g, "
                "paged MAE pick differs on %u groups, bytes on %u, lane writer mismatches %u\n", groups, four, mismatch,
                ref_err, six_err, mae_differs, mae_bits, lane_mismatch);
    return failures == 0 ? 0 : 1;
}
