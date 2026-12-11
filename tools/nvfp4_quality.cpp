// Host-only NVFP4 investigation. Build with -std=c++20 -O3 -Iinclude.
// Input: one or more KVQ1 captures from tools/qwen35/dump_attention_kv.py.
#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace cs = strix::attn::cache_shadow;
namespace kn = strix::attn::kv_nvfp4;
namespace rc = strix::kv::row_codec;
namespace sf = strix::weight::scalar_float;
constexpr unsigned group = kn::group;

template<class T>
std::vector<T> read(std::istream& file, std::size_t n) {
    std::vector<T> result(n);
    if (!file.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(n * sizeof(T))))
        throw std::runtime_error("short KVQ1 input");
    return result;
}

struct Capture {
    unsigned rows, kh, qh, dim;
    std::vector<std::uint16_t> k, v;
    std::vector<float> q;
};

Capture load(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    const auto header = read<std::uint32_t>(in, 5);
    Capture c{header[1], header[2], header[3], header[4], {}, {}, {}};
    if (header[0] != 0x3151564bU || c.rows == 0 || c.rows > 131072 || c.kh == 0 ||
        c.qh < c.kh || c.qh > 128 || c.qh % c.kh != 0 || c.dim == 0 || c.dim > 512 || c.dim % group != 0)
        throw std::runtime_error("invalid KVQ1 header");
    const auto n = std::size_t(c.rows) * c.kh * c.dim;
    c.k = read<std::uint16_t>(in, n);
    c.v = read<std::uint16_t>(in, n);
    c.q = read<float>(in, std::size_t(c.rows) * c.qh * c.dim);
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing KVQ1 data");
    return c;
}

enum class Codec { bf16, legacy, legacy_away, int4, int8, pow2_near, ideal, e4_near, e4_up, e4_two, e4_channel, e4_rotate };

struct Stats {
    double squares = 0.0, maximum = 0.0;
    std::size_t count = 0;
    void add(double delta) {
        squares += delta * delta;
        maximum = std::max(maximum, std::abs(delta));
        ++count;
    }
    double mse() const { return count == 0 ? 0.0 : squares / static_cast<double>(count); }
};

struct ScaleStats {
    std::size_t groups = 0, clips = 0, no_code7 = 0, ties = 0, order_bits = 0;
    double max_clip = 0;
    void observe_scale(float amax, float scale) {
        ++groups;
        if (amax == 0) return;
        const double clipped = 1.0 - static_cast<double>(scale) * 6 / amax;
        if (clipped > 1e-6) ++clips;
        max_clip = std::max(max_clip, clipped);
    }
};

bool midpoint(float x) {
    return x == 0.25F || x == 0.75F || x == 1.25F || x == 1.75F ||
           x == 2.5F || x == 3.5F || x == 5.0F;
}

void hadamard(std::span<float> x) {
    // Orthonormal H16. Applying twice restores the feature basis.
    for (unsigned stride = 1; stride < x.size(); stride *= 2)
        for (unsigned i = 0; i < x.size(); i += 2 * stride)
            for (unsigned j = i; j < i + stride; ++j) {
                const float a = x[j], b = x[j + stride];
                x[j] = a + b;
                x[j + stride] = a - b;
            }
    for (auto& a : x) a *= 0.25F;
}

float maximum(std::span<const float> x) {
    float amax = 0;
    for (const float a : x) amax = std::max(amax, std::abs(a));
    return amax;
}

float outer_scale(float amax, Codec codec) {
    if (amax == 0) return 1;
    if (codec == Codec::e4_two || codec == Codec::e4_channel || codec == Codec::e4_rotate)
        return amax / 2688.0F; // 6 * 448.
    return std::exp2(std::ceil(std::log2(amax / 2688.0F)));
}

void quant_group(std::span<float> x, Codec codec, float outer, ScaleStats& scales) {
    std::array<std::uint8_t, group / 2> packed{};
    std::array<std::int8_t, group> packed8{};
    std::uint16_t scale_bits{};
    if (codec == Codec::int4) {
        if (cs::encode_group4(x.data(), packed.data(), scale_bits)) throw std::runtime_error("int4 encode failed");
        for (unsigned j = 0; j < group; ++j)
            x[j] = cs::q4_value<cs::Form::i4>(packed.data(), &scale_bits, j);
        return;
    }
    if (codec == Codec::int8) {
        if (cs::encode_group(x.data(), packed8.data(), scale_bits)) throw std::runtime_error("int8 encode failed");
        for (unsigned j = 0; j < group; ++j)
            x[j] = cs::Int8G16::decode(packed8[j], cs::Int8G16::scale_value(scale_bits));
        return;
    }
    const float amax = maximum(x);
    if (amax == 0) return;
    float d = amax / 6.0F;
    float inner = 1;
    if (codec == Codec::pow2_near) d = std::exp2(std::round(std::log2(d)));
    if (codec != Codec::ideal && codec != Codec::pow2_near) {
        const float want = d / outer;
        auto code = sf::e4m3_encode(want);
        if (codec == Codec::e4_up && code < 0x7eU && sf::e4m3(code) < want) ++code;
        inner = sf::e4m3(code);
        d = kn::group_multiplier(code, outer);
    } else {
        outer = d;
    }
    scales.observe_scale(amax, d);
    bool used7 = false;
    for (auto& a : x) {
        const float ratio = d == 0 ? 0 : a / d;
        const auto code = sf::e2m1_encode(ratio);
        used7 |= (code & 7U) == 7U;
        const float mag = std::abs(ratio);
        scales.ties += midpoint(mag);
        const float decoded = kn::value(code, d);
        const float alternate = (sf::e2m1(code) * inner) * outer;
        scales.order_bits += std::bit_cast<std::uint32_t>(decoded) != std::bit_cast<std::uint32_t>(alternate);
        a = decoded;
    }
    scales.no_code7 += !used7;
}

void legacy_head(std::span<const std::uint16_t> input, std::span<float> output, Codec codec, ScaleStats& stats) {
    std::array<std::uint8_t, 256> codes{}, hip_codes{};
    std::array<std::uint8_t, 32> scales{};
    std::array<std::uint16_t, 32> hip_scales{};
    float outer{};
    if (!rc::detail::pack_head<kn::form, false>(input, nullptr, nullptr, nullptr) ||
        !rc::detail::pack_head<kn::form, true>(input, codes.data(), scales.data(), &outer) ||
        cs::encode_fp4_head(input.data(), static_cast<unsigned>(input.size()), hip_codes.data(), hip_scales.data()))
        throw std::runtime_error("legacy encode failed");
    for (unsigned g = 0; g < input.size() / group; ++g) {
        bool used7 = false;
        const float mult = kn::group_multiplier(scales[g], outer);
        for (unsigned j = 0; j < group; ++j) {
            const unsigned i = g * group + j;
            const unsigned code = (codes[i / 2] >> (4 * (i % 2))) & 15U;
            const float a = kn::value(code, mult);
            const float b = cs::q4_value<cs::Form::fp4>(hip_codes.data() + g * group / 2, hip_scales.data() + g, j);
            if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b) || codes[i / 2] != hip_codes[i / 2])
                throw std::runtime_error("legacy HIP/CUDA shadow host parity mismatch");
            const float source = cs::bf16_value(input[i]);
            const float ratio = std::abs(source / mult);
            const bool tie = midpoint(ratio);
            stats.ties += tie;
            const unsigned chosen = codec == Codec::legacy_away && tie && (code & 1U) == 0U &&
                sf::e2m1(static_cast<std::uint8_t>(code & 7U)) < ratio ? code + 1U : code;
            output[i] = kn::value(chosen, mult);
            used7 |= (chosen & 7U) == 7U;
        }
        ++stats.groups;
        stats.no_code7 += !used7;
    }
}

std::vector<float> quantize(const Capture& c, std::span<const std::uint16_t> input,
                            Codec codec, ScaleStats& stats) {
    std::vector<float> out(input.size());
    std::transform(input.begin(), input.end(), out.begin(), cs::bf16_value);
    if (codec == Codec::bf16) return out;
    if (codec == Codec::e4_channel) {
        std::vector<float> outer(c.kh);
        for (unsigned p = 0; p < c.rows; ++p)
            for (unsigned h = 0; h < c.kh; ++h)
                outer[h] = std::max(outer[h], maximum(std::span(out).subspan((std::size_t(p) * c.kh + h) * c.dim, c.dim)));
        for (auto& a : outer) a = outer_scale(a, codec);
        for (unsigned p = 0; p < c.rows; p += group)
            for (unsigned h = 0; h < c.kh; ++h)
                for (unsigned d = 0; d < c.dim; ++d) {
                    std::array<float, group> x{};
                    const unsigned n = std::min(group, c.rows - p);
                    for (unsigned j = 0; j < n; ++j) x[j] = out[(std::size_t(p + j) * c.kh + h) * c.dim + d];
                    quant_group(x, codec, outer[h], stats);
                    for (unsigned j = 0; j < n; ++j) out[(std::size_t(p + j) * c.kh + h) * c.dim + d] = x[j];
                }
        return out;
    }
    for (std::size_t at = 0; at < input.size(); at += c.dim) {
        auto head = std::span(out).subspan(at, c.dim);
        const auto bits = input.subspan(at, c.dim);
        if (codec == Codec::legacy || codec == Codec::legacy_away) {
            legacy_head(bits, head, codec, stats);
            continue;
        }
        if (codec == Codec::e4_near) {
            std::array<std::uint8_t, 256> codes{};
            std::array<std::uint16_t, 32> scales{};
            if (cs::encode_fp4_head<cs::Form::fp4_rne>(bits.data(), c.dim, codes.data(), scales.data()))
                throw std::runtime_error("E4M3 RNE encode failed");
            const int outer = kn::rne_outer_exponent(sf::bf16_encode(maximum(head)));
            for (unsigned g = 0; g < c.dim / group; ++g) {
                auto x = head.subspan(g * group, group);
                const auto sc = kn::rne_scale_code(sf::bf16_encode(maximum(x)), outer);
                const float mult = kn::group_multiplier(sc, sf::pow2f(outer));
                const float inner = sf::e4m3(sc);
                stats.observe_scale(maximum(x), mult);
                bool used7 = false;
                for (unsigned j = 0; j < group; ++j) {
                    const unsigned i = g * group + j;
                    const auto code = kn::rne_code(bits[i], outer, inner);
                    const auto packed = (codes[i / 2] >> (4 * (i % 2))) & 15U;
                    const float a = kn::value(code, mult);
                    const float b = cs::q4_value<cs::Form::fp4_rne>(codes.data(), scales.data(), i);
                    if (packed != code || std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b))
                        throw std::runtime_error("RNE HIP/CUDA shadow host parity mismatch");
                    stats.ties += mult != 0 && midpoint(std::abs(x[j] / mult));
                    x[j] = a;
                    used7 |= (code & 7U) == 7U;
                }
                stats.no_code7 += !used7;
            }
            continue;
        }
        if (codec == Codec::e4_rotate)
            for (unsigned d = 0; d < c.dim; d += group) hadamard(head.subspan(d, group));
        const float outer = outer_scale(maximum(head), codec);
        for (unsigned d = 0; d < c.dim; d += group) {
            auto x = head.subspan(d, group);
            quant_group(x, codec, outer, stats);
            if (codec == Codec::e4_rotate) hadamard(x);
        }
    }
    return out;
}

double dot(std::span<const float> a, std::span<const float> b, bool fp32) {
    double exact = 0;
    float approx = 0;
    for (unsigned j = 0; j < a.size(); ++j) {
        if (fp32) approx = std::fma(a[j], b[j], approx);
        else exact += static_cast<double>(a[j]) * b[j];
    }
    return fp32 ? static_cast<double>(approx) : exact;
}

double normalize(std::span<double> scores) {
    const double hi = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (const double a : scores) sum += std::exp(a - hi);
    return hi + std::log(sum);
}

struct Attention { double kl_sum = 0, kl_max = 0; std::size_t queries = 0; Stats output, score; };

Attention attention(const Capture& c, std::span<const float> k, std::span<const float> v,
                    std::span<const float> refk, std::span<const float> refv,
                    bool tiles, bool fp32) {
    Attention result;
    const unsigned probes = std::min(16U, c.rows);
    const double scale = 1.0 / std::sqrt(c.dim);
    std::vector<double> ref(c.rows), cand(c.rows), ref_out(c.dim), cand_out(c.dim);
    for (unsigned last = c.rows - probes; last < c.rows; ++last) {
        std::vector<bool> bf16(last + 1);
        for (unsigned p = 0; p <= last; ++p)
            bf16[p] = tiles && kn::tile_from_bf16(p - p % kn::tile, last);
        for (unsigned h = 0; h < c.qh; ++h) {
            const unsigned kh = h / (c.qh / c.kh);
            const auto q = std::span(c.q).subspan((std::size_t(last) * c.qh + h) * c.dim, c.dim);
            for (unsigned p = 0; p <= last; ++p) {
                const auto at = (std::size_t(p) * c.kh + kh) * c.dim;
                ref[p] = scale * dot(q, refk.subspan(at, c.dim), false);
                cand[p] = scale * dot(q, (bf16[p] ? refk : k).subspan(at, c.dim), fp32);
                result.score.add(cand[p] - ref[p]);
            }
            const double ref_lse = normalize(std::span(ref).first(last + 1));
            const double cand_lse = normalize(std::span(cand).first(last + 1));
            double kl = 0;
            std::ranges::fill(ref_out, 0.0);
            std::ranges::fill(cand_out, 0.0);
            for (unsigned p = 0; p <= last; ++p) {
                const auto at = (std::size_t(p) * c.kh + kh) * c.dim;
                const double r = std::exp(ref[p] - ref_lse), a = std::exp(cand[p] - cand_lse);
                kl += r * (ref[p] - ref_lse - cand[p] + cand_lse);
                for (unsigned j = 0; j < c.dim; ++j) {
                    ref_out[j] += r * refv[at + j];
                    const float val = (bf16[p] ? refv : v)[at + j];
                    if (fp32)
                        cand_out[j] = std::fma(static_cast<float>(a), val, static_cast<float>(cand_out[j]));
                    else
                        cand_out[j] += a * val;
                }
            }
            result.kl_sum += std::max(0.0, kl);
            result.kl_max = std::max(result.kl_max, kl);
            ++result.queries;
            for (unsigned j = 0; j < c.dim; ++j) result.output.add(cand_out[j] - ref_out[j]);
        }
    }
    return result;
}

void compare(const Capture& c) {
    ScaleStats unused;
    const auto refk = quantize(c, c.k, Codec::bf16, unused), refv = quantize(c, c.v, Codec::bf16, unused);
    using enum Codec;
    struct Arm { std::string_view name; Codec k, v; bool tiles = true, fp32 = false; };
    constexpr Arm arms[] = {
        {"BF16/FP32 dot+AV", bf16, bf16, true, true},
        {"legacy all shadow", legacy, legacy, false},
        {"legacy", legacy, legacy},
        {"legacy FP32 dot/AV", legacy, legacy, true, true},
        {"legacy ties away", legacy_away, legacy_away},
        {"int4", int4, int4},
        {"int8", int8, int8},
        {"pow2 nearest", pow2_near, pow2_near},
        {"ideal scaled E2M1", ideal, ideal},
        {"E4M3 up + pow2 outer", e4_up, e4_up},
        {"E4M3 RNE + pow2 outer", e4_near, e4_near},
        {"E4M3 RNE + FP32 row outer", e4_two, e4_two},
        {"channel K + FP32 head outer", e4_channel, e4_two},
        {"Hadamard16 K", e4_rotate, e4_two},
        {"K8/V E4M3 RNE", int8, e4_near},
        {"K8/V legacy", int8, legacy},
        {"K legacy/V8", legacy, int8},
        {"K BF16/V E4M3 RNE", bf16, e4_near},
        {"K E4M3 RNE/V BF16", e4_near, bf16},
    };
    std::cout << "rows=" << c.rows << " kv_heads=" << c.kh << " q_heads=" << c.qh << " dim=" << c.dim
              << " last-row shadow keys=" << kn::shadow_keys(c.rows - 1U) << '\n'
              << "arm\tK MSE\tK max\tV MSE\tV max\tscore MSE\tKL mean\tKL max\tAV MSE\tAV max"
              << "\tK groups/clip/no6/ties/order/max_clip\tV groups/clip/no6/ties/order/max_clip\n";
    for (const auto& arm : arms) {
        ScaleStats ks, vs;
        const auto k = quantize(c, c.k, arm.k, ks), v = quantize(c, c.v, arm.v, vs);
        Stats kerr, verr;
        for (std::size_t i = 0; i < k.size(); ++i) {
            kerr.add(static_cast<double>(k[i]) - refk[i]);
            verr.add(static_cast<double>(v[i]) - refv[i]);
        }
        const auto a = attention(c, k, v, refk, refv, arm.tiles, arm.fp32);
        std::cout << arm.name << '\t' << kerr.mse() << '\t' << kerr.maximum << '\t'
                  << verr.mse() << '\t' << verr.maximum << '\t' << a.score.mse() << '\t'
                  << a.kl_sum / static_cast<double>(a.queries) << '\t' << a.kl_max << '\t'
                  << a.output.mse() << '\t' << a.output.maximum;
        for (auto s : {ks, vs})
            std::cout << '\t' << s.groups << '/' << s.clips << '/' << s.no_code7 << '/' << s.ties << '/' << s.order_bits << '/' << s.max_clip;
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: nvfp4_quality CAPTURE.kv [CAPTURE.kv ...]\n";
        return 2;
    }
    try {
        std::cout << std::scientific << std::setprecision(6);
        for (int i = 1; i < argc; ++i) {
            std::cout << argv[i] << '\n';
            compare(load(argv[i]));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
