// KV shadow contract (strix/attn/cache_shadow.hpp): the shared writer reference reproduces, bit for bit and flag for
// flag, the scalar form of the engine mirror writers it replaces (FP32 master -> F16 halves; FP32 master -> int8 codes
// with one FP16 scale per 16 features; position-tag check), on edge values and on random rows. The 4-bit forms of a BF16
// master (Int4G16, Fp4G16) are checked against FP64: nearest code on their grid, the NVFP4 row codec's values bit for bit,
// flags, and the element error of the read on outlier-bearing rows.
#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/decode_kv.hpp"
#include "strix/attn/kv_int8_token.hpp"
#include "strix/attn/kv_bf16_window.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/session/kv_row_codec.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <bit>
#include <array>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace cs = strix::attn::cache_shadow;

namespace {

int failures = 0;
void expect(bool ok, const char* what, std::uint64_t at) {
    if (!ok) {
        ++failures;
        if (failures < 20)
            std::fprintf(stderr, "FAIL %s at %llu\n", what, static_cast<unsigned long long>(at));
    }
}

// --- the engine's mirror writers, transcribed statement by statement (per-thread bodies run serially) ---
unsigned private_mirror_f16(const float* k, const float* v, const std::uint64_t* tags, std::uint64_t from, unsigned rows,
                            unsigned width, _Float16* hk, _Float16* hv) {
    unsigned failure = 0U;
    for (std::size_t index = 0; index < std::size_t(rows) * width; index += 4U) {
        const auto p = from + index / width;
        if (index % width == 0 && tags[p] != p)
            failure |= 2U;
        const auto at = std::size_t(p) * width + index % width;
        bool overflow = false;
        for (unsigned j = 0; j < 4; ++j) {
            const auto x = static_cast<_Float16>(k[at + j]), y = static_cast<_Float16>(v[at + j]);
            overflow |= (__builtin_bit_cast(unsigned short, x) & 0x7c00U) == 0x7c00U ||
                        (__builtin_bit_cast(unsigned short, y) & 0x7c00U) == 0x7c00U;
            hk[at + j] = x;
            hv[at + j] = y;
        }
        if (overflow)
            failure |= 4U;
    }
    return failure;
}
constexpr unsigned kv8_group = 16U;
void kv8_finite(float x, unsigned* failure) {
    if ((__builtin_bit_cast(unsigned, x) & 0x7f800000U) == 0x7f800000U)
        *failure |= 1U;
}
float kv8_abs(float x) { return __builtin_bit_cast(float, __builtin_bit_cast(unsigned, x) & 0x7fffffffU); }
unsigned short kv8_scale_bits(float amax, unsigned* failure) {
    const auto d = static_cast<_Float16>(amax / 127.0F);
    const auto bits = __builtin_bit_cast(unsigned short, d);
    if ((bits & 0x7c00U) == 0x7c00U)
        *failure |= 4U;
    return bits;
}
float kv8_scale_value(unsigned short bits) { return float(__builtin_bit_cast(_Float16, bits)); }
int kv8_code(float x, float d) {
    if (d == 0.0F)
        return 0;
    float c = __builtin_rintf(x / d);
    c = c > 127.0F ? 127.0F : (c < -127.0F ? -127.0F : c);
    return int(c);
}
unsigned private_mirror_kv8(const float* k, const float* v, const std::uint64_t* tags, std::uint64_t from, unsigned rows,
                            unsigned width, std::int8_t* ck, std::int8_t* cv, std::uint16_t* sk, std::uint16_t* sv) {
    unsigned failure = 0U;
    const unsigned groups = width / kv8_group;
    for (unsigned y = 0; y < 2U; ++y)
        for (std::size_t group_index = 0; group_index < std::size_t(rows) * groups; ++group_index) {
            const bool value = y != 0;
            const auto p = from + group_index / groups;
            if (!value && group_index % groups == 0 && tags[p] != p)
                failure |= 2U;
            const auto at = std::size_t(p) * width + (group_index % groups) * kv8_group;
            const float* src = (value ? v : k) + at;
            float x[kv8_group];
            float amax = 0.0F;
            for (unsigned j = 0; j < kv8_group; ++j)
                x[j] = src[j];
            for (unsigned j = 0; j < kv8_group; ++j) {
                kv8_finite(x[j], &failure);
                const float a = kv8_abs(x[j]);
                amax = a > amax ? a : amax;
            }
            const auto bits = kv8_scale_bits(amax, &failure);
            const float d = kv8_scale_value(bits);
            std::int8_t* codes = (value ? cv : ck) + at;
            for (unsigned j = 0; j < kv8_group; ++j)
                codes[j] = std::int8_t(kv8_code(x[j], d));
            (value ? sv : sk)[std::size_t(p) * groups + group_index % groups] = bits;
        }
    return failure;
}
// The FAST reader's conversions of a row the shadow does not hold yet.
float private_rounded(float x, unsigned* failure) {
    const auto h = static_cast<_Float16>(x);
    if ((__builtin_bit_cast(unsigned short, h) & 0x7c00U) == 0x7c00U)
        *failure |= 4U;
    return float(h);
}
float private_half_value(unsigned bits16) { return float(__builtin_bit_cast(_Float16, (unsigned short)bits16)); }

float bits_f(std::uint32_t b) { return __builtin_bit_cast(float, b); }
std::uint32_t f_bits(float x) { return __builtin_bit_cast(std::uint32_t, x); }

void fill_edges(std::vector<float>& x) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float edges[] = {0.0F, -0.0F, 1.0F, -1.0F, 65504.0F, 65519.99F, 65520.0F, -65520.0F, 6.1035156e-5F, 5.9604645e-8F,
                           2.9802322e-8F, 8.940697e-8F, 1e-30F, inf, -inf, nan, 8.3e6F, 8.4e6F, 127.0F, 63.5F, 0.5F, 1.5F,
                           bits_f(0x7f7fffffU), bits_f(0x00000001U), bits_f(0x80000001U), 3.0e-3F};
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = edges[i % (sizeof(edges) / sizeof(edges[0]))];
}

void f16_case(const std::vector<float>& k, const std::vector<float>& v, const std::vector<std::uint64_t>& tags,
              std::uint64_t from, unsigned rows, unsigned width, const char* what) {
    const std::size_t n = k.size();
    std::vector<_Float16> pk(n), pv(n);
    std::vector<std::uint16_t> sk(n, 0x1212U), sv(n, 0x1212U);  // rows outside the launch: same filler bytes
    std::memset(pk.data(), 0x12, n * sizeof(_Float16));
    std::memset(pv.data(), 0x12, n * sizeof(_Float16));
    const unsigned fp = private_mirror_f16(k.data(), v.data(), tags.data(), from, rows, width, pk.data(), pv.data());
    const unsigned fs = cs::mirror_f16_ref<cs::Tagged>(k.data(), v.data(), tags.data(), from, rows, width, sk.data(),
                                                       sv.data());
    expect(fp == fs, what, fp * 16U + fs);
    for (std::size_t i = 0; i < n; ++i) {
        expect(__builtin_bit_cast(std::uint16_t, pk[i]) == sk[i] && __builtin_bit_cast(std::uint16_t, pv[i]) == sv[i],
               what, i);
        const float a = cs::F16::decode(sk[i]), b = private_half_value(sk[i]);
        expect(f_bits(a) == f_bits(b) || (std::isnan(a) && std::isnan(b)), "f16 decode", i);
    }
}

void i8_case(const std::vector<float>& k, const std::vector<float>& v, const std::vector<std::uint64_t>& tags,
             std::uint64_t from, unsigned rows, unsigned width, const char* what) {
    const std::size_t n = k.size(), ns = n / kv8_group;
    std::vector<std::int8_t> pck(n, 7), pcv(n, 7), sck(n, 7), scv(n, 7);
    std::vector<std::uint16_t> psk(ns, 9U), psv(ns, 9U), ssk(ns, 9U), ssv(ns, 9U);
    const unsigned fp = private_mirror_kv8(k.data(), v.data(), tags.data(), from, rows, width, pck.data(), pcv.data(),
                                           psk.data(), psv.data());
    const unsigned fs = cs::mirror_i8g16_ref<cs::Tagged>(k.data(), v.data(), tags.data(), from, rows, width, sck.data(),
                                                         scv.data(), ssk.data(), ssv.data());
    expect(fp == fs, what, fp * 16U + fs);
    expect(pck == sck && pcv == scv && psk == ssk && psv == ssv, what, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        const float d = cs::Int8G16::scale_value(ssk[i / kv8_group]);
        const float a = cs::Int8G16::decode(sck[i], d), b = d * float(int(pck[i]));
        expect(f_bits(a) == f_bits(b) || (std::isnan(a) && std::isnan(b)), "i8g16 decode", i);
    }
}

void run(unsigned slots, unsigned width, std::uint64_t from, unsigned rows, bool edges, bool bad_tag, std::mt19937& rng,
         const char* what) {
    std::vector<float> k(std::size_t(slots) * width), v(k.size());
    if (edges) {
        fill_edges(k);
        fill_edges(v);
        std::reverse(v.begin(), v.end());
    } else {
        std::normal_distribution<float> nd(0.0F, 1.0F);
        std::uniform_int_distribution<int> ex(-20, 12);
        for (std::size_t i = 0; i < k.size(); ++i) {
            k[i] = std::ldexp(nd(rng), ex(rng));
            v[i] = std::ldexp(nd(rng), ex(rng) / 2);
        }
    }
    std::vector<std::uint64_t> tags(slots);
    for (unsigned p = 0; p < slots; ++p)
        tags[p] = p;
    if (bad_tag)
        tags[from + rows / 2U] += 1U;
    f16_case(k, v, tags, from, rows, width, what);
    i8_case(k, v, tags, from, rows, width, what);
}

void reader_tests(std::mt19937& rng) {
    // The reader's on-the-fly F16 rounding == encode + decode with the same overflow bit.
    std::uniform_int_distribution<std::uint32_t> any;
    for (unsigned i = 0; i < 2000000U; ++i) {
        const float x = bits_f(any(rng));
        unsigned fp = 0U;
        const float a = private_rounded(x, &fp);
        const auto h = cs::F16::encode(x);
        const unsigned fs = cs::half_special(h) ? cs::flag_overflow : 0U;
        const float b = cs::F16::decode(h);
        expect(fp == fs && (f_bits(a) == f_bits(b) || (std::isnan(a) && std::isnan(b))), "reader f16", i);
    }
    // Two-lane combine of half-group maxima (Count 8 reader) == the group maximum of the writer.
    std::normal_distribution<float> nd(0.0F, 3.0F);
    for (unsigned t = 0; t < 20000U; ++t) {
        float x[16];
        for (float& e : x)
            e = nd(rng);
        float lo = 0.0F, hi = 0.0F, all = 0.0F;
        for (unsigned j = 0; j < 8; ++j)
            lo = cs::Int8G16::max_step(lo, cs::Int8G16::magnitude(x[j]));
        for (unsigned j = 8; j < 16; ++j)
            hi = cs::Int8G16::max_step(hi, cs::Int8G16::magnitude(x[j]));
        for (unsigned j = 0; j < 16; ++j)
            all = cs::Int8G16::max_step(all, cs::Int8G16::magnitude(x[j]));
        expect(f_bits(cs::Int8G16::max_step(lo, hi)) == f_bits(all) && f_bits(cs::Int8G16::max_step(hi, lo)) == f_bits(all),
               "two-lane maximum", t);
    }
}

// --- 4-bit shadows of a BF16 master vs FP64 ---
std::uint16_t to_bf16(float x) { return static_cast<std::uint16_t>(__builtin_bit_cast(std::uint32_t, x) >> 16U); }
double grid_gap(double r) {  // distance from r to the nearest signed E2M1 value
    static constexpr double g[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double best = 1e300;
    for (double v : g)
        best = std::min(best, std::min(std::fabs(r - v), std::fabs(r + v)));
    return best;
}
std::vector<std::uint16_t> bf16_rows(unsigned rows, unsigned width, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::uniform_int_distribution<unsigned> pick(0U, width - 1U);
    std::vector<std::uint16_t> x(std::size_t(rows) * width);
    for (unsigned p = 0; p < rows; ++p) {
        const float row_scale = std::ldexp(1.0F, int(p % 9U) - 4);
        for (unsigned i = 0; i < width; ++i)
            x[std::size_t(p) * width + i] = to_bf16(n(rng) * row_scale);
        for (unsigned o = 0; o < 3U; ++o)  // outlier channels (the case per-token 4-bit forms lose)
            x[std::size_t(p) * width + pick(rng)] = to_bf16(n(rng) * row_scale * 24.0F);
        if (p % 7U == 5U)  // a zero group and a tiny group
            for (unsigned i = 0; i < 32U; ++i)
                x[std::size_t(p) * width + i] = i < 16U ? std::uint16_t(0U) : to_bf16(n(rng) * 1e-30F);
    }
    return x;
}
template <cs::Form F>
void q4_case(unsigned rows, unsigned width, unsigned head_dim, std::mt19937& rng, double rel_limit, const char* what) {
    namespace sf = strix::weight::scalar_float;
    const auto k = bf16_rows(rows, width, rng), v = bf16_rows(rows, width, rng);
    std::vector<std::uint8_t> ck(std::size_t(rows) * width / 2U), cv(ck.size());
    std::vector<std::uint16_t> sk(std::size_t(rows) * width / cs::group), sv(sk.size());
    const unsigned failure = cs::mirror_q4_bf16_ref<F>(k.data(), v.data(), nullptr, 0U, rows, width, head_dim, ck.data(),
                                                       cv.data(), sk.data(), sv.data());
    expect(failure == 0U, what, 0U);
    double err2 = 0.0, ref2 = 0.0;
    for (unsigned plane = 0; plane < 2U; ++plane) {
        const auto& x = plane == 0U ? k : v;
        const auto& c = plane == 0U ? ck : cv;
        const auto& sc = plane == 0U ? sk : sv;
        for (unsigned p = 0; p < rows; ++p) {
            const std::uint8_t* rc = c.data() + std::size_t(p) * width / 2U;
            const std::uint16_t* rs = sc.data() + std::size_t(p) * width / cs::group;
            for (unsigned i = 0; i < width; ++i) {
                const double xi = double(cs::bf16_value(x[std::size_t(p) * width + i]));
                const float q = cs::q4_value<F>(rc, rs, i);
                err2 += (xi - double(q)) * (xi - double(q));
                ref2 += xi * xi;
                if constexpr (F == cs::Form::fp4) {
                    const double step = 2.0 * double(cs::bf16_value(rs[i / cs::group]));  // 2^e of the group
                    // nearest E2M1 point of x / 2^e (ties either way), and the group covered: |x| <= 6 * 2^e
                    expect(std::fabs(xi / step - double(q) / step) <= grid_gap(xi / step) + 1e-12, what, i);
                    expect(std::fabs(xi) <= 6.0 * step, what, i);
                } else {
                    const double d = double(cs::F16::decode(rs[i / cs::group]));
                    if (d == 0.0) {
                        expect(q == 0.0F, what, i);
                    } else {
                        const double r = xi / d, code = double(q) / d;
                        const double nearest = std::max(-7.0, std::min(7.0, std::nearbyint(r)));
                        expect(std::fabs(code - nearest) <= 1e-9 || std::fabs(std::fabs(r - code) - 0.5) <= 1e-9, what, i);
                    }
                }
            }
            if constexpr (F == cs::Form::fp4) {  // the NVFP4 row codec (kv-nvfp4-g16-row-pow2-v1), head by head
                namespace rcd = strix::kv::row_codec;
                for (unsigned h = 0; h < width / head_dim; ++h) {
                    std::vector<std::uint8_t> codes(head_dim / 2U), scales(head_dim / cs::group);
                    float outer = 0.0F;
                    const bool ok = rcd::detail::pack_head<strix::kv::Form::nvfp4_g16_row, true>(
                        std::span<const std::uint16_t>(x.data() + std::size_t(p) * width + std::size_t(h) * head_dim, head_dim),
                        codes.data(), scales.data(), &outer);
                    expect(ok, what, p);
                    for (unsigned i = 0; i < head_dim; ++i) {
                        const unsigned nib = (codes[i / 2U] >> (4U * (i % 2U))) & 15U;
                        const unsigned mine = (rc[(h * head_dim + i) / 2U] >> (4U * (i % 2U))) & 15U;
                        expect(nib == mine, "fp4 codes == row codec", i);
                        const double codec = double(sf::e2m1(std::uint8_t(nib))) * double(sf::e4m3(scales[i / cs::group])) *
                                             double(outer);
                        const float mine_v = cs::q4_value<F>(rc, rs, h * head_dim + i);
                        expect(double(mine_v) == codec, "fp4 value == row codec value", i);
                    }
                }
            }
        }
    }
    const double rel = std::sqrt(err2 / ref2);
    std::printf("%s: rel-L2 %.4f over %u x %u (outliers, scaled rows)\n", what, rel, rows, width);
    expect(rel < rel_limit, what, 0U);
}
void q4_tests(std::mt19937& rng) {
    namespace sf = strix::weight::scalar_float;
    for (unsigned c = 0; c < 16U; ++c) {  // nibble table == E2M1 (signed zero included)
        const float mine = cs::Fp4G16::decode(c, 0.5F), ref = sf::e2m1(std::uint8_t(c));
        expect(__builtin_bit_cast(std::uint32_t, mine) == __builtin_bit_cast(std::uint32_t, ref), "e2m1 table", c);
        expect(cs::Int4G16::widen(c) == (c < 8U ? int(c) : int(c) - 16), "int4 widen", c);
    }
    for (int e = -133; e <= 127; ++e)
        expect(double(cs::bf16_value(cs::pow2_bf16(e))) == std::ldexp(1.0, e), "pow2_bf16 exact", std::uint64_t(e + 200));
    q4_case<cs::Form::i4>(64U, 1024U, 256U, rng, 0.12, "int4 g16");
    q4_case<cs::Form::fp4>(64U, 1024U, 256U, rng, 0.15, "nvfp4 g16 row");
    q4_case<cs::Form::fp4>(16U, 512U, 128U, rng, 0.15, "nvfp4 g16 row (head 128)");
    // flags: a NaN raises flag_nonfinite (both forms); an int4 scale beyond the half range raises flag_overflow
    std::vector<std::uint16_t> k(512U, to_bf16(1.0F)), v(512U, to_bf16(1.0F));
    std::vector<std::uint8_t> ck(256U), cv(256U);
    std::vector<std::uint16_t> sk(32U), sv(32U);
    k[17] = 0x7fc0U;
    expect((cs::mirror_q4_bf16_ref<cs::Form::i4>(k.data(), v.data(), nullptr, 0U, 1U, 512U, 256U, ck.data(), cv.data(),
                                                sk.data(), sv.data()) & cs::flag_nonfinite) != 0U, "int4 nan flag", 0U);
    expect((cs::mirror_q4_bf16_ref<cs::Form::fp4>(k.data(), v.data(), nullptr, 0U, 1U, 512U, 256U, ck.data(), cv.data(),
                                                 sk.data(), sv.data()) & cs::flag_nonfinite) != 0U, "fp4 nan flag", 0U);
    k[17] = to_bf16(1e6F);
    expect(cs::mirror_q4_bf16_ref<cs::Form::i4>(k.data(), v.data(), nullptr, 0U, 1U, 512U, 256U, ck.data(), cv.data(),
                                               sk.data(), sv.data()) == cs::flag_overflow, "int4 overflow flag", 0U);
    expect(cs::mirror_q4_bf16_ref<cs::Form::fp4>(k.data(), v.data(), nullptr, 0U, 1U, 512U, 256U, ck.data(), cv.data(),
                                                sk.data(), sv.data()) == 0U, "fp4 1e6 finite", 0U);
    expect(cs::shadow_bytes(cs::Form::i4, 4U, 1024U) == 4U * 2U * (512U + 128U), "4-bit shadow bytes", 0U);
}

// --kv nvfp4 stays the power-of-two scale form (default arm of the encoder, unchanged); --kv nvfp4-rne (Form::fp4_rne) is a
// separate opt-in form: full E4M3 group scales, its own identity, other bytes on a group whose amax / 6 is not a power of two.
void nvfp4_rne_is_opt_in() {
    expect(std::string(cs::name(cs::Form::fp4)) == "kv-nvfp4-g16-row-pow2-v1", "default fp4 identity is pow2", 0U);
    expect(std::string(cs::name(cs::Form::fp4_rne)) == "kv-nvfp4-g16-row-e4m3-rne-v1", "rne identity", 0U);
    std::array<std::uint16_t, 32> x{};
    for (unsigned i = 0; i < x.size(); ++i) x[i] = to_bf16(0.37F * float(int(i % 7U) - 3));
    x[0] = to_bf16(3.1F);   // group 0 amax / 6 = 0.5167: pow2 scale 1.0 (ceil), E4M3 RNE keeps ~0.5
    x[16] = to_bf16(-5.3F);
    std::array<std::uint8_t, 16> c0{}, c1{}, c2{};
    std::array<std::uint16_t, 2> e0{}, e1{}, e2{};
    expect(cs::encode_fp4_head(x.data(), 32U, c0.data(), e0.data()) == 0U, "default encode ok", 0U);
    expect(cs::encode_fp4_head<cs::Form::fp4>(x.data(), 32U, c1.data(), e1.data()) == 0U, "explicit fp4 encode ok", 0U);
    expect(c0 == c1 && e0 == e1, "default encode == explicit pow2 form", 0U);
    for (auto e : e0) expect((e & 0x7fU) == 0U, "default group scale is a power of two", e);
    expect(cs::encode_fp4_head<cs::Form::fp4_rne>(x.data(), 32U, c2.data(), e2.data()) == 0U, "rne encode ok", 0U);
    expect(c0 != c2 || e0 != e2, "rne form encodes differently", 0U);
    bool full_scale = false;
    for (auto e : e2) full_scale = full_scale || (e & 0x7fU) != 0U;
    expect(full_scale, "rne group scale carries E4M3 mantissa bits", 0U);
}

// The portable half (strix/numeric/f16_bits.hpp, used where _Float16 is missing: MSVC hosts, nvcc) == the contract's half
// on this compiler, and both == the FP64 binary16 definition: every bit pattern decodes exactly; every half, every midpoint
// between neighbours (ties to the even code), one float ulp either side of it, overflow and random floats encode alike.
double half_ref(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(double(m), -24) : std::ldexp(double(1024 + m), e - 25);
    return (h & 0x8000U) ? -v : v;
}
void portable_half_tests(std::mt19937& rng) {
    namespace fb = strix::numeric::f16_bits;
    for (std::uint32_t h = 0; h < 65536U; ++h) {
        const auto b = static_cast<std::uint16_t>(h);
        const float s = fb::f16_bits_to_f32(b), c = cs::f16_decode(b);
        if (cs::half_special(b)) {
            expect((s != s) == ((h & 0x3ffU) != 0U) && (c != c) == ((h & 0x3ffU) != 0U), "half decode special", h);
            continue;
        }
        expect(f_bits(s) == f_bits(c) && double(s) == half_ref(b), "half decode", h);
        expect(fb::f32_to_f16_bits(s) == b && cs::f16_encode(s) == b, "half encode exact", h);
    }
    for (std::uint32_t h = 0; h < 0x7bffU; ++h) {  // midpoints of the positive finite neighbours h, h + 1 (sign mirrored)
        const double mid = (half_ref(std::uint16_t(h)) + half_ref(std::uint16_t(h + 1U))) / 2.0;
        const float x = static_cast<float>(mid);
        expect(double(x) == mid, "half midpoint representable", h);
        const auto even = std::uint16_t((h & 1U) ? h + 1U : h);
        for (const float sgn : {1.0F, -1.0F}) {
            const auto want = std::uint16_t(even | (sgn < 0.0F ? 0x8000U : 0U));
            expect(fb::f32_to_f16_bits(sgn * x) == want && cs::f16_encode(sgn * x) == want, "half encode tie", h);
            const float up = std::nextafter(sgn * x, sgn * 1e30F), down = std::nextafter(sgn * x, 0.0F);
            const auto hi = std::uint16_t((h + 1U) | (sgn < 0.0F ? 0x8000U : 0U)), lo = std::uint16_t(h | (sgn < 0.0F ? 0x8000U : 0U));
            expect(fb::f32_to_f16_bits(up) == hi && cs::f16_encode(up) == hi, "half encode above tie", h);
            expect(fb::f32_to_f16_bits(down) == lo && cs::f16_encode(down) == lo, "half encode below tie", h);
        }
    }
    expect(fb::f32_to_f16_bits(65520.0F) == 0x7c00U && cs::f16_encode(65520.0F) == 0x7c00U, "half overflow", 0);
    expect(fb::f32_to_f16_bits(std::nextafter(65520.0F, 0.0F)) == 0x7bffU, "half max finite", 0);
    expect(fb::f32_to_f16_bits(0x1p-25F) == 0U && fb::f32_to_f16_bits(std::nextafter(0x1p-25F, 1.0F)) == 1U, "half min subnormal", 0);
    std::uniform_int_distribution<std::uint32_t> any;
    for (unsigned t = 0; t < 4000000U; ++t) {
        const float x = bits_f(any(rng));
        if (x != x) continue;
        expect(fb::f32_to_f16_bits(x) == cs::f16_encode(x), "half encode random", t);
    }
    // Code rounding of the 8- and 4-bit forms: nearest, ties to even (the portable rint on MSVC hosts).
    const float ties[] = {0.5F, 1.5F, 2.5F, 3.5F, -0.5F, -2.5F, -3.5F, 6.5F, -6.5F, 2.4999998F, 126.5F};
    const int want4[] = {0, 2, 2, 4, 0, -2, -4, 6, -6, 2, 7}, want8[] = {0, 2, 2, 4, 0, -2, -4, 6, -6, 2, 126};
    for (unsigned i = 0; i < sizeof(ties) / sizeof(ties[0]); ++i) {
        expect(cs::Int4G16::code(ties[i], 1.0F) == want4[i], "int4 code rint", i);
        expect(cs::Int8G16::code(ties[i], 1.0F) == want8[i], "int8 code rint", i);
    }
}

// Compare the mixed writer to the two independent homogeneous writers at nonzero row offsets.
void mixed_bf16() {
    constexpr auto form = cs::Form::k8v4;
    constexpr unsigned width = 64U, rows = 4U, groups = width / cs::group;
    constexpr auto k_stride = cs::code_bytes(cs::plane_form(form, false), width);
    constexpr auto v_stride = cs::code_bytes(cs::plane_form(form, true), width);
    static_assert(k_stride == width && v_stride == width / 2U);
    static_assert(cs::shadow_bytes(form, rows, width) == rows * (k_stride + v_stride + 4U * groups));
    static_assert(cs::shadow_bytes(form, 1U, 1024U) == 1792U);

    std::array<std::uint16_t, rows * width> k{}, v{};
    std::array<float, rows * width> fk{}, fv{};
    for (unsigned i = 0; i < k.size(); ++i) {
        k[i] = std::uint16_t((i % 2U == 0U ? 0x4000U : 0xc000U) + i % 113U);
        v[i] = std::uint16_t((i % 3U == 0U ? 0x3d80U : 0xbd80U) + i % 79U);
    }
    k[width + 17U] = 0x7fc0U;   // NaN on K
    v[2U * width + 2U] = 0x4a00U;  // scale overflow on V
    for (unsigned i = 0; i < k.size(); ++i) {
        fk[i] = cs::bf16_value(k[i]);
        fv[i] = cs::bf16_value(v[i]);
    }

    constexpr std::uint8_t sentinel = 0xaaU;
    std::array<std::uint8_t, rows * k_stride> ck{};
    std::array<std::uint8_t, rows * v_stride> cv{}, i4k{}, i4v{};
    std::array<std::int8_t, rows * k_stride> i8k{}, i8v{};
    std::array<std::uint16_t, rows * groups> sk{}, sv{}, i8sk{}, i8sv{}, i4sk{}, i4sv{};
    ck.fill(sentinel);
    cv.fill(sentinel);
    sk.fill(sentinel);
    sv.fill(sentinel);
    const std::uint64_t tags[rows] = {0U, 7U, 2U, 3U};
    const auto flags = cs::mirror_q4_bf16_ref<form, cs::Tagged>(k.data(), v.data(), tags, 1U, 2U, width, width,
                                                              ck.data(), cv.data(), sk.data(), sv.data());
    expect(flags == (cs::flag_nonfinite | cs::flag_overflow | cs::flag_tag), "mixed combined flags", flags);
    expect(cs::mirror_q4_bf16_ref<form>(k.data(), v.data(), nullptr, 1U, 0U, width, width,
                                       ck.data(), cv.data(), sk.data(), sv.data()) == 0U, "mixed empty range", 0U);
    (void)cs::mirror_i8g16_ref(fk.data(), fv.data(), nullptr, 1U, 2U, width, i8k.data(), i8v.data(), i8sk.data(), i8sv.data());
    (void)cs::mirror_q4_bf16_ref<cs::Form::i4>(k.data(), v.data(), nullptr, 1U, 2U, width, width,
                                               i4k.data(), i4v.data(), i4sk.data(), i4sv.data());
    for (unsigned p = 0; p < rows; ++p) {
        const bool written = p == 1U || p == 2U;
        for (unsigned i = 0; i < k_stride; ++i) {
            const auto at = p * k_stride + i;
            expect(ck[at] == (written ? std::uint8_t(i8k[at]) : sentinel), "mixed K bytes/stride", at);
            if (written)
                expect(cs::plane_value<form, false>(ck.data() + p * k_stride, sk.data() + p * groups, i) ==
                           cs::Int8G16::decode(int(i8k[at]), cs::Int8G16::scale_value(i8sk[p * groups + i / cs::group])),
                       "mixed K value", at);
        }
        for (unsigned i = 0; i < v_stride; ++i) {
            const auto at = p * v_stride + i;
            expect(cv[at] == (written ? i4v[at] : sentinel), "mixed V bytes/stride", at);
        }
        for (unsigned g = 0; g < groups; ++g) {
            const unsigned at = p * groups + g;
            expect(sk[at] == (written ? i8sk[at] : sentinel), "mixed K scales", at);
            expect(sv[at] == (written ? i4sv[at] : sentinel), "mixed V scales", at);
        }
        if (written)
            for (unsigned i = 0; i < width; ++i) {
                const auto got = cs::plane_value<form, true>(cv.data() + p * v_stride, sv.data() + p * groups, i);
                const auto ref = cs::q4_value<cs::Form::i4>(i4v.data() + p * v_stride, i4sv.data() + p * groups, i);
                expect(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(ref), "mixed V value", i);
            }
    }
}

namespace dk = strix::attn::decode_kv;

void vector_read_tests() {
    for (unsigned i = 0; i < 65536U; ++i) {
        const unsigned high = i ^ 0x8155U;
        const auto packed = i | (high << 16U);
        float actual[2];
        dk::unpack16<dk::Word16::bf16>(packed, actual);
        expect(f_bits(actual[0]) == (i << 16U) && f_bits(actual[1]) == (high << 16U), "packed BF16", i);
        dk::unpack16<dk::Word16::fp16>(packed, actual);
        expect(f_bits(actual[0]) == f_bits(kv8_scale_value(static_cast<std::uint16_t>(i))) &&
                   f_bits(actual[1]) == f_bits(kv8_scale_value(static_cast<std::uint16_t>(high))), "packed FP16", i);
    }
    for (unsigned i = 0; i < 256U; ++i) {
        const unsigned bytes[] = {i, i ^ 0x80U, i ^ 0xffU, i ^ 0x51U};
        const auto packed = bytes[0] | (bytes[1] << 8U) | (bytes[2] << 16U) | (bytes[3] << 24U);
        for (const std::uint16_t scale_bits : std::array<std::uint16_t, 5>{0, 1, 0x8000, 0x3456, 0x7bff}) {
            const float scale = kv8_scale_value(scale_bits);
            float actual[4];
            dk::unpack_int8(packed, scale, actual);
            for (unsigned f = 0; f < 4U; ++f) {
                const int code = int(bytes[f]) - (bytes[f] & 128U ? 256 : 0);
                expect(f_bits(actual[f]) == f_bits(scale * float(code)), "packed signed Int8G16", i);
            }
        }
    }
}

void paged_read_tests() {
    constexpr unsigned page_rows = 8U, width = 32U;
    constexpr std::uint32_t pages[] = {3, 0, 2, 4, 1};
    constexpr unsigned rows = std::size(pages) * page_rows;
    const dk::PageMap map{pages, 3U};
    std::uint16_t physical[rows * width]{};
    const std::uint16_t* slots[std::size(pages)];
    for (unsigned j = 0; j < std::size(pages); ++j)
        slots[j] = physical + pages[j] * page_rows * width;
    for (unsigned logical = 0; logical < rows; ++logical) {
        const std::uint64_t expected = pages[logical / page_rows] * page_rows + logical % page_rows;
        expect(map.row(logical) == expected && dk::PageMap{}.row(logical) == logical, "pool row map", logical);
        expect(dk::pointer_page_row<page_rows>(slots, 16U, logical, width) == physical + expected * width + 16U,
               "pointer page with plane offset", logical);
    }

    // The per-token format keeps two FP32 scale arrays after the bytes of both planes.
    // Use separately initialized scales and mixed signs to catch wrong token/head/plane addresses.
    namespace tok = strix::attn::kv_int8_token;
    constexpr unsigned heads = 2U, dim = width / heads, plane_codes = 2U * width;
    struct TokenRow {
        std::int8_t codes[plane_codes];
        float scales[2U * heads];
    };
    static_assert(sizeof(TokenRow) == tok::row_bytes(width, heads));
    TokenRow input[rows]{};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned f = 0; f < plane_codes; ++f)
            input[r].codes[f] = static_cast<std::int8_t>(int((r * 37U + f * 11U) % 255U) - 127);
        for (unsigned h = 0; h < 2U * heads; ++h)
            input[r].scales[h] = r == 0U ? 0.0F : float(r + 1U) / float(h + 3U);
    }
    for (unsigned p = 0; p < rows; ++p) {
        const auto r = map.row(p);
        for (unsigned plane = 0; plane < 2U; ++plane)
            for (unsigned head = 0; head < heads; ++head)
                for (unsigned f = 0; f < dim; ++f) {
                    const float want = float(input[r].codes[plane * width + head * dim + f]) *
                                       input[r].scales[plane * heads + head];
                    expect(f_bits(tok::load(input, r, width, heads, plane, head, dim, f)) == f_bits(want),
                           "paged per-token int8", p);
                }
    }
}

void ordered_read_tests() {
    // Each work-group writes one partial per split; its eight value lanes
    // apply keys lane, lane+8, ... in order, independent of the prefetch batch.
    constexpr unsigned tile_size = 256U, lanes = 8U;
    for (const unsigned context : {1U, 7U, 9U, 31U, 127U, 256U, 257U, 2047U, 2048U, 2049U}) {
        std::vector<float> baseline, pipelined;
        for (unsigned begin = 0; begin < context; begin += tile_size) {
            const unsigned count = std::min(tile_size, context - begin);
            for (unsigned lane = 0; lane < lanes; ++lane) {
                float before = 0.0F, after = 0.0F;
                const auto load = [begin, count](unsigned j) {
                    expect(j < count, "causal read bound", begin + j);
                    const auto key = begin + j;
                    return std::ldexp(float(int(key % 41U) - 20), int(key % 31U) - 20);
                };
                const auto weight = [begin](unsigned j) { return 1.0F / float(3U + (begin + j) % 19U); };
                for (unsigned j = lane; j < count; j += lanes)
                    before = std::fma(weight(j), load(j), before);
                unsigned next = lane;
                dk::ordered_batches<4U>(lane, lanes, count, load, [&](unsigned j, float value) {
                    expect(j == next, "incumbent value order", begin + j);
                    next += lanes;
                    after = std::fma(weight(j), value, after);
                });
                expect(f_bits(before) == f_bits(after), "split value partial", begin + lane);
                baseline.push_back(before);
                pipelined.push_back(after);
            }
        }
        float ref = 0.0F, actual = 0.0F;
        for (std::size_t j = 0; j < baseline.size(); ++j) {
            const float scale = 1.0F / float(j + 1U);
            ref = std::fma(baseline[j], scale, ref);
            actual = std::fma(pipelined[j], scale, actual);
        }
        expect(f_bits(actual) == f_bits(ref), "ordered merge", context);
    }
}

}  // namespace

int main() {
    mixed_bf16();
    constexpr strix::attn::KvBf16Window record;
    constexpr strix::attn::KvBf16Window extended{256U, 1024U};
    constexpr strix::attn::KvBf16Window no_recent{256U, 0U};
    static_assert(record.reads_bf16(0U, 8191U, 256U));
    static_assert(record.reads_bf16(7936U, 8191U, 256U));
    static_assert(!record.reads_bf16(7680U, 8191U, 256U));
    static_assert(extended.reads_bf16(7168U, 8191U, 256U));
    static_assert(!extended.reads_bf16(6912U, 8191U, 256U));
    static_assert(extended.reads_bf16(7168U, 8192U, 256U));
    static_assert(!extended.reads_bf16(7168U, 8447U, 256U));
    static_assert(!extended.reads_bf16(8192U, 8191U, 256U));
    static_assert(!no_recent.reads_bf16(7936U, 8191U, 256U));
    static_assert(extended.reads_bf16(256U, 511U, 256U));
    std::mt19937 rng(20261122U);
    run(8U, 64U, 0U, 8U, true, false, rng, "edges");
    run(12U, 512U, 3U, 7U, true, true, rng, "edges bad tag");
    for (unsigned t = 0; t < 40U; ++t)
        run(20U, t % 2U ? 512U : 256U, t % 5U, 8U + t % 8U, false, t % 7U == 3U, rng, "random");
    reader_tests(rng);
    vector_read_tests();
    paged_read_tests();
    ordered_read_tests();
    q4_tests(rng);
    nvfp4_rne_is_opt_in();
    portable_half_tests(rng);
    if (failures != 0) {
        std::fprintf(stderr, "cache_shadow_tests: %d failures\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("cache_shadow_tests: ok");
    return EXIT_SUCCESS;
}
