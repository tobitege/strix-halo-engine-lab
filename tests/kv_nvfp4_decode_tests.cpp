// Host tests of strix/attn/kv_nvfp4_decode.hpp: the NVFP4 K/V shadow contract read by cuda_core attention_decode_nvfp4
// (storage layout, BF16 sink / recent tile policy, dequantisation == the row codec's values, bytes read per decode step, and the
// tile-split online-softmax merge the CUDA body performs, against a one-pass softmax over the same decoded values).
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

namespace kn = strix::attn::kv_nvfp4;
namespace sf = strix::weight::scalar_float;
namespace rc = strix::kv::row_codec;
using strix::kv::Form;

constexpr unsigned kHeads = 4, kDim = 256, kLayers = 16;  // Qwen dense 27B full-attention layers (config: 24 heads, 4 kv heads, 256)

std::uint16_t bf16_bits(float x) { return sf::bf16_encode(x); }
float bf16_value(std::uint16_t b) { return sf::u2f(std::uint32_t{b} << 16U); }

void layout() {
    const auto row = strix::kv::head_row_bytes(kn::form, kDim);
    check(row.codes == 128 && row.scales == 16 && row.outer == 4, "row = 128 B codes + 16 B E4M3 multipliers + 4 B outer");
    check(kn::shadow_row_bytes(kDim) == 296 && kn::bf16_row_bytes(kDim) == 1024, "K+V per key per kv head: 296 B vs 1024 B");
    const auto lay = strix::kv::plane_layout(kn::form, {kHeads, kDim}, 8192);
    check(lay && lay->bytes == std::uint64_t{kHeads} * 8192U * 148U, "plane bytes = kv_heads * rows * 148");
    check(lay && lay->scale_offset == std::uint64_t{kHeads} * 8192U * 128U && lay->outer_offset == lay->scale_offset + std::uint64_t{kHeads} * 8192U * 16U,
          "[head][row] arrays: codes, then scales, then outer");
    check(strix::kv::bytes_per_token(kn::form, {kHeads, kDim}) == 2U * kHeads * 148U, "kv_storage bytes_per_token agrees (1184 B per token per layer)");
}

void rne_grid() {
    // Fit the entire finite BF16 range into the common HIP/CUDA scale
    // representation. The normal cases also check the scale against FP64.
    for (unsigned b = 1; b < 0x7f80U; ++b) {
        const int outer = kn::rne_outer_exponent(b);
        const auto sc = kn::rne_scale_code(b, outer);
        const auto inner = sf::e4m3(sc);
        const auto d = kn::group_multiplier(sc, sf::pow2f(outer));
        const double wanted = std::ldexp(static_cast<double>(bf16_value(static_cast<std::uint16_t>(b))), -outer) / 6.0;
        if (sc > 1U && outer < 117) {
            const double distance = std::abs(wanted - inner);
            check(distance <= std::abs(wanted - sf::e4m3(static_cast<std::uint8_t>(sc - 1U))) &&
                  (sc == 126U || distance <= std::abs(wanted - sf::e4m3(static_cast<std::uint8_t>(sc + 1U)))),
                  "RNE scale is a nearest E4M3 value");
        }
        const auto half = bf16_value(kn::rne_hip_scale(sc, outer));
        check(half * 2.0F == d && std::isfinite(6.0F * d), "HIP folded BF16 scale is exact and dequant stays finite");
    }
    constexpr float midpoint[] = {0.25F, 0.75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F};
    for (unsigned i = 0; i < std::size(midpoint); ++i) {
        const unsigned even = (i + 1U) & ~1U;
        const float x = midpoint[i] * 1.375F;
        check(kn::rne_code(bf16_bits(x), 0, 1.375F) == even &&
              kn::rne_code(bf16_bits(-x), 0, 1.375F) == (even | 8U), "scaled E2M1 midpoint is ties-to-even");
    }
}

void policy() {
    // last = 1000: tile 0 holds the sink keys, tiles 2 and 3 hold keys of the last 256; only tile 1 (keys 256..511) reads the shadow
    check(kn::tile_from_bf16(0, 1000) && !kn::tile_from_bf16(256, 1000) && kn::tile_from_bf16(512, 1000) && kn::tile_from_bf16(768, 1000),
          "last 1000: tiles 0, 2, 3 BF16, tile 1 shadow");
    check(kn::shadow_keys(1000) == 256 && kn::shadow_keys(100) == 0 && kn::shadow_keys(511) == 0, "short rows read BF16 only");
    // last = 8191: keys 7936..8191 are exactly the last tile; tiles 0 and 31 BF16
    check(kn::tile_from_bf16(0, 8191) && kn::tile_from_bf16(7936, 8191) && !kn::tile_from_bf16(7680, 8191) && kn::shadow_keys(8191) == 8192 - 512,
          "last 8191: first and last tile BF16, 7680 keys on the shadow");
    // last = 8192: the last 256 keys straddle two tiles
    check(kn::tile_from_bf16(8192, 8192) && kn::tile_from_bf16(7936, 8192) && !kn::tile_from_bf16(7680, 8192), "last 8192: the recent window covers two tiles");
    // the policy depends only on (begin, last)
    for (std::uint64_t last : {255ULL, 256ULL, 700ULL, 4095ULL, 131071ULL}) {
        std::uint64_t keys = 0;
        for (std::uint64_t b = 0; b <= last; b += kn::tile)
            if (kn::tile_from_bf16(b, last)) keys += std::min<std::uint64_t>(kn::tile, last + 1U - b);
        check(keys + kn::shadow_keys(last) == last + 1U, "BF16 tiles + shadow tiles cover the row exactly");
        check(keys >= std::min<std::uint64_t>(last + 1U, 512U) || last + 1U <= 512U, "at least the sink and the recent keys are BF16");
    }
}

void bytes() {
    // bytes read by one decode step over 16 layers (K and V), BF16 vs the shadow with the sink / recent tiles on BF16
    for (const auto last : {8191ULL, 32767ULL, 131071ULL}) {
        const std::uint64_t bf = (last + 1U) * kn::bf16_row_bytes(kDim) * kHeads * kLayers;
        const std::uint64_t q4 = kn::read_bytes(last, kHeads, kDim, kLayers);
        const double ratio = double(q4) / double(bf);
        std::printf("kv bytes/step last=%llu bf16=%.1f MiB nvfp4=%.1f MiB ratio=%.4f\n", (unsigned long long)last, double(bf) / 1048576.0, double(q4) / 1048576.0, ratio);
        check(ratio > 0.289 && ratio < 0.35, "shadow step reads 0.29 .. 0.35 of the BF16 bytes");
        check(last != 131071ULL || ratio < 0.293, "at 131K the ratio is within 1.5 % of the 296/1024 floor");
    }
}

std::vector<std::uint16_t> random_row(std::mt19937& g, unsigned n, float spread) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> row(n);
    for (unsigned i = 0; i < n; ++i) row[i] = bf16_bits(normal(g) * (1.0F + spread * float(i % 16 == 0)));
    return row;
}

// Dequantise element i of a packed head row exactly as the CUDA reader does (nibble of the lane's code word, group multiplier).
float read_value(const std::uint8_t* codes, const std::uint8_t* scales, float outer, unsigned i) {
    const float mult = kn::group_multiplier(scales[i / kn::group], outer);
    const unsigned word = codes[i / 2U];
    return kn::value((word >> (4U * (i & 1U))) & 15U, mult);
}

void codec_values() {
    std::mt19937 g(7);
    double dot = 0, na = 0, nb = 0;
    unsigned compared = 0;
    for (int trial = 0; trial < 64; ++trial) {
        const auto row = random_row(g, kDim, trial % 4 == 0 ? 8.0F : 0.0F);
        std::vector<std::uint8_t> codes(kDim / 2U), scales(kDim / kn::group);
        float outer = 0.0F;
        check(rc::detail::pack_head<Form::nvfp4_g16_row, true>(row, codes.data(), scales.data(), &outer), "row codec packs a finite BF16 row");
        for (unsigned i = 0; i < kDim; ++i) {
            // the codec's definition: E2M1 * E4M3 multiplier * outer power of two (exact)
            const unsigned nib = (codes[i / 2U] >> (4U * (i & 1U))) & 15U;
            const float want = sf::e2m1(static_cast<std::uint8_t>(nib)) * sf::e4m3(scales[i / kn::group]) * outer;
            const float got = read_value(codes.data(), scales.data(), outer, i);
            check(std::memcmp(&want, &got, sizeof want) == 0, "reader dequantisation == codec definition, bitwise");
            const float x = bf16_value(row[i]);
            dot += double(x) * got, na += double(x) * x, nb += double(got) * got;
            ++compared;
        }
    }
    const double cosine = dot / std::sqrt(na * nb);
    std::printf("nvfp4 row cosine over %u values = %.5f\n", compared, cosine);
    check(cosine > 0.985, "E2M1 row reconstruction cosine > 0.985");
}

// One-pass softmax attention of `g` query vectors over keys [0, n) with the given key / value readers, in double.
struct Head {
    std::vector<float> k, v;  // [n][dim] decoded values
};

void tile_merge() {
    std::mt19937 g(11);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const unsigned dim = 32, n = 700, groups = 6;  // 3 tiles of 256, last = 699
    const unsigned last = n - 1;
    std::vector<float> keys(std::size_t{n} * dim), vals(keys.size());
    for (auto& x : keys) x = normal(g);
    for (auto& x : vals) x = normal(g);
    std::vector<std::vector<float>> q(groups, std::vector<float>(dim));
    for (auto& h : q) for (auto& x : h) x = normal(g) * 0.5F;
    const float scale = 1.0F / std::sqrt(float(dim));
    for (unsigned h = 0; h < groups; ++h) {
        // one pass in double
        std::vector<double> s(n);
        double m = -1e300;
        for (unsigned k = 0; k < n; ++k) {
            double a = 0;
            for (unsigned d = 0; d < dim; ++d) a += double(q[h][d]) * keys[std::size_t{k} * dim + d];
            s[k] = a * scale, m = std::max(m, s[k]);
        }
        std::vector<double> ref(dim, 0.0);
        double l = 0;
        for (unsigned k = 0; k < n; ++k) {
            const double w = std::exp(s[k] - m);
            l += w;
            for (unsigned d = 0; d < dim; ++d) ref[d] += w * vals[std::size_t{k} * dim + d];
        }
        // tile split in float, as the kernel: per tile maximum, exp, denominator, value sums; ordered merge
        const unsigned tiles = last / kn::tile + 1U;
        std::vector<float> tm(tiles), tl(tiles), to(std::size_t{tiles} * dim);
        for (unsigned t = 0; t < tiles; ++t) {
            const unsigned b = t * kn::tile, e = std::min(n, b + kn::tile);
            float mt = -INFINITY;
            for (unsigned k = b; k < e; ++k) mt = std::max(mt, float(s[k]));
            float lt = 0;
            for (unsigned k = b; k < e; ++k) {
                const float w = std::exp(float(s[k]) - mt);
                lt += w;
                for (unsigned d = 0; d < dim; ++d) to[std::size_t{t} * dim + d] += w * vals[std::size_t{k} * dim + d];
            }
            tm[t] = mt, tl[t] = lt;
        }
        float M = -INFINITY;
        for (unsigned t = 0; t < tiles; ++t) M = std::max(M, tm[t]);
        float den = 0;
        std::vector<float> num(dim, 0.0F);
        for (unsigned t = 0; t < tiles; ++t) {
            const float w = std::exp(tm[t] - M);
            den = std::fmaf(w, tl[t], den);
            for (unsigned d = 0; d < dim; ++d) num[d] = std::fmaf(w, to[std::size_t{t} * dim + d], num[d]);
        }
        double worst = 0;
        for (unsigned d = 0; d < dim; ++d) worst = std::max(worst, std::fabs(double(num[d] / den) - ref[d] / l));
        check(worst < 2e-5, "tile-split merge == one-pass softmax (float rounding)");
    }
}

// Int4G16 trait: layout bytes, step bytes and values == strix/attn/cache_shadow.hpp (encode_group4 + Int4G16 decode).
void int4_trait() {
    namespace cs = strix::attn::cache_shadow;
    const auto lay = kn::int4_layout(kHeads, kDim, 8192);
    check(lay.row.codes == 128 && lay.row.scales == 32 && lay.row.outer == 0 && lay.scale_offset == 4ULL * 8192 * 128 &&
              lay.bytes == 4ULL * 8192 * 160 && kn::shadow_row_bytes(kDim, true) == 320,
          "int4 layout: 128 code bytes + 16 half scales per head row (160 B), K+V 320 B per key per kv head");
    check(kn::int4_layout(kHeads, 120, 8192).bytes == 0 && kn::int4_layout(0, kDim, 8192).bytes == 0, "int4 layout refuses dim % 16 != 0");
    for (const auto last : {8191ULL, 32767ULL, 131071ULL}) {
        const std::uint64_t bf = (last + 1U) * kn::bf16_row_bytes(kDim) * kHeads * kLayers;
        const double ratio = double(kn::read_bytes(last, kHeads, kDim, kLayers, true)) / double(bf);
        std::printf("kv bytes/step last=%llu int4 ratio=%.4f\n", (unsigned long long)last, ratio);
        check(ratio > 0.3125 && ratio < 0.37, "int4 step reads 0.31 .. 0.37 of the BF16 bytes");
    }
    std::mt19937 g(11);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    unsigned bad = 0;
    for (unsigned t = 0; t < 2000; ++t) {
        float x[kn::group];
        for (auto& v : x) v = bf16_value(bf16_bits(normal(g) * (t % 7U == 0U ? 40.0F : 1.0F)));
        std::uint8_t codes[kn::group / 2];
        std::uint16_t scale = 0;
        bad += cs::encode_group4(x, codes, scale) != 0U;
        const float d = cs::f16_decode(scale);
        for (unsigned j = 0; j < kn::group; ++j) {
            const unsigned nib = (codes[j / 2U] >> (4U * (j & 1U))) & 15U;
            const int c = cs::Int4G16::code(x[j], d);
            bad += kn::int4_value(nib, d) != d * float(c);
            bad += std::fabs(double(x[j]) - double(d) * c) > 0.5 * double(d) * (1.0 + 1e-6) && std::fabs(x[j]) <= 7.0 * d;
        }
    }
    check(bad == 0, "int4 values: widen(nibble) * half scale == encode_group4 codes, within half a step of the BF16 value");
}
}  // namespace

int main() {
    layout();
    rne_grid();
    policy();
    bytes();
    codec_values();
    tile_merge();
    int4_trait();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("kv_nvfp4_decode_tests: ok");
    return 0;
}
