// Large-M dense GEMM (dense_big.hpp): BITWISE equality with the decode GEMV/mma kernels (dense_rows, dense_gate_up_silu_rows,
// nvfp4_dense_rows) row by row for bf16, q8_0 and nvfp4, with 3-term (exact) activation splits, plus FAST terms 2/1 against
// dense_rows under the matching arithmetic, residual and silu_mul epilogues. Run: cuda_core_dense_big_test [--bench]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/dense_big.hpp"
#include "strix/cuda_core/dense_prefill.hpp"
#include "strix/cuda_core/nvfp4.hpp"

namespace cc = strix::cuda_core;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static int g_fail = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

template <class T>
static T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&d), h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct W {
    cc::DenseWeight w;
    void* mem = nullptr;
};

static W make_weight(cc::WeightFormat f, std::uint32_t out, std::uint32_t in, std::mt19937& rng) {
    W r;
    r.w.format = f;
    r.w.out = out;
    r.w.in = in;
    std::normal_distribution<float> nd(0.0f, 0.02f);
    if (f == cc::WeightFormat::bf16 || f == cc::WeightFormat::nvfp4) {
        std::vector<std::uint16_t> h(static_cast<std::size_t>(out) * in);
        for (auto& v : h) { const __nv_bfloat16 b = __float2bfloat16_rn(nd(rng)); v = __bfloat16_as_ushort(b); }
        std::uint16_t* d = dev(h);
        if (f == cc::WeightFormat::bf16) {
            r.mem = d;
            r.w.data = d;
        } else {
            void* t = nullptr;
            CK(cudaMalloc(&t, cc::nvfp4_bytes(out, in)));
            float gs = 1.0f;
            CK(cc::nvfp4_quantize_bf16(d, out, in, t, &gs, nullptr));
            CK(cudaDeviceSynchronize());
            CK(cudaFree(d));
            r.mem = t;
            r.w.data = t;
            r.w.gscale = gs;
        }
    } else {
        const std::size_t nb = static_cast<std::size_t>(out) * (in / 32);
        std::vector<unsigned char> h(nb * 34);
        for (std::size_t b = 0; b < nb; ++b) {
            const __half d = __float2half_rn(std::abs(nd(rng)) * 0.05f + 1e-4f);
            std::memcpy(&h[b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) h[b * 34 + 2 + i] = static_cast<unsigned char>(static_cast<int>(rng() % 255) - 127);
        }
        r.mem = dev(h);
        r.w.data = r.mem;
    }
    return r;
}

static std::vector<float> make_x(std::uint32_t rows, std::uint32_t in, std::mt19937& rng) {
    std::vector<float> x(static_cast<std::size_t>(rows) * in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t i = 0; i < x.size(); ++i) {
        float v = nd(rng) * (1.0f + static_cast<float>(i % 7));
        if (i % 97 == 0) v *= 40.0f;
        x[i] = v;
    }
    return x;
}

// windowed reference: dense_rows in windows of 32 rows
static void ref_rows(const cc::DenseWeight& w, const float* x, float* y, std::uint32_t rows, const float* resid) {
    for (std::uint32_t r = 0; r < rows; r += 32) {
        const std::uint32_t n = std::min<std::uint32_t>(32, rows - r);
        CK(cc::dense_rows(w, x + static_cast<std::size_t>(r) * w.in, y + static_cast<std::size_t>(r) * w.out, n,
                          resid ? resid + static_cast<std::size_t>(r) * w.out : nullptr, nullptr));
    }
}

static std::size_t diff_count(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) ++n;
    return n;
}

static void test_one(cc::WeightFormat f, std::uint32_t out, std::uint32_t in, std::uint32_t rows, int terms, std::mt19937& rng) {
    const char* fn = f == cc::WeightFormat::bf16 ? "bf16" : f == cc::WeightFormat::q8_0 ? "q8_0" : "nvfp4";
    std::printf("%s out %u in %u rows %u terms %d\n", fn, out, in, rows, terms);
    const cc::DenseArith saved = cc::dense_arith();
    cc::set_dense_arith(terms == 3 ? cc::DenseArith::mma3 : terms == 2 ? cc::DenseArith::mma2 : cc::DenseArith::mma1);
    W w = make_weight(f, out, in, rng);
    const std::vector<float> hx = make_x(rows, in, rng);
    float* x = dev(hx);
    std::vector<float> hr(static_cast<std::size_t>(rows) * out);
    for (auto& v : hr) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.01f;
    float* resid = dev(hr);
    float *yref = nullptr, *ybig = nullptr, *yref2 = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&yref), hr.size() * 4));
    CK(cudaMalloc(reinterpret_cast<void**>(&yref2), hr.size() * 4));
    CK(cudaMalloc(reinterpret_cast<void**>(&ybig), hr.size() * 4));
    std::vector<float> a(hr.size()), b(hr.size());

    cc::BigAct act;
    CK(cc::dense_big_split(x, rows, in, f, terms, &act, nullptr));
    // plain
    ref_rows(w.w, x, yref, rows, nullptr);
    CK(cc::dense_big_gemm(w.w, act, ybig, nullptr, cc::BigEpi::none, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), yref, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), ybig, b.size() * 4, cudaMemcpyDeviceToHost));
    std::size_t d = diff_count(a, b);
    std::printf("  plain: %zu / %zu elements differ\n", d, a.size());
    expect(d == 0, std::string(fn) + " plain bitwise");
    // residual (in place)
    CK(cudaMemcpy(ybig, resid, hr.size() * 4, cudaMemcpyDeviceToDevice));
    ref_rows(w.w, x, yref, rows, resid);
    CK(cc::dense_big_gemm(w.w, act, ybig, ybig, cc::BigEpi::residual, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), yref, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), ybig, b.size() * 4, cudaMemcpyDeviceToHost));
    d = diff_count(a, b);
    std::printf("  residual: %zu differ\n", d);
    expect(d == 0, std::string(fn) + " residual bitwise");
    // gate/up silu: gate = w, up = second weight; reference dense_gate_up_silu_rows in windows
    {
        W up = make_weight(f, out, in, rng);
        for (std::uint32_t r = 0; r < rows; r += 32)
            CK(cc::dense_gate_up_silu_rows(w.w, up.w, x + static_cast<std::size_t>(r) * in, yref2 + static_cast<std::size_t>(r) * out,
                                           std::min<std::uint32_t>(32, rows - r), nullptr));
        CK(cc::dense_big_gemm(w.w, act, ybig, nullptr, cc::BigEpi::none, nullptr));  // gate sums
        float* y3 = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&y3), hr.size() * 4));
        CK(cc::dense_big_gemm(up.w, act, y3, ybig, cc::BigEpi::silu_mul, nullptr));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(a.data(), yref2, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), y3, b.size() * 4, cudaMemcpyDeviceToHost));
        d = diff_count(a, b);
        std::printf("  gate/up silu: %zu differ\n", d);
        expect(d == 0, std::string(fn) + " gate_up_silu bitwise");
        CK(cudaFree(y3));
        CK(cudaFree(up.mem));
    }
    cc::set_dense_arith(saved);
    CK(cudaFree(x)); CK(cudaFree(resid)); CK(cudaFree(yref)); CK(cudaFree(yref2)); CK(cudaFree(ybig)); CK(cudaFree(w.mem));
}

// EXACT schedule for a BF16-exact operand (bf16_rows / core::exact_bf16_planes): the one-plane split gives the same bits
// as the three-term chain, plain and with the rounded epilogue, and the plain one-plane tile matches the three-term compact
// tile for <= 32 outputs. Rows scaled to ~1e-36 drive subnormal products and accumulators through the MMA chain.
static void test_exact_operand(std::uint32_t out, std::uint32_t in, std::uint32_t rows, std::mt19937& rng) {
    std::printf("bf16 exact operand out %u in %u rows %u\n", out, in, rows);
    W w = make_weight(cc::WeightFormat::bf16, out, in, rng);
    std::vector<float> hx = make_x(rows, in, rng);
    for (std::size_t i = 0; i < hx.size(); ++i) {
        const float scale = (i / in) % 5 == 0 ? 1.0e-36f : 1.0f;
        hx[i] = __bfloat162float(__float2bfloat16_rn(hx[i] * scale));
    }
    float* x = dev(hx);
    const std::size_t n = static_cast<std::size_t>(rows) * out;
    float* y[4] = {};
    for (auto& p : y) CK(cudaMalloc(reinterpret_cast<void**>(&p), n * 4));
    cc::BigAct act;
    CK(cc::dense_big_split(x, rows, in, cc::WeightFormat::bf16, 3, &act, nullptr));
    if (out <= 32) {
        CK(cc::dense_big_bf16_compact(w.w, act, y[0], cc::BigEpi::none, nullptr, nullptr));
        CK(cc::dense_big_bf16_compact(w.w, act, y[1], cc::BigEpi::round_bf16, nullptr, nullptr));
    } else {
        CK(cc::dense_big_gemm(w.w, act, y[0], nullptr, cc::BigEpi::none, nullptr));
        CK(cc::dense_big_gemm(w.w, act, y[1], nullptr, cc::BigEpi::round_bf16, nullptr));
    }
    CK(cc::dense_big_split(x, rows, in, cc::WeightFormat::bf16, 1, &act, nullptr));  // reuses the plane scratch
    CK(cc::dense_big_gemm(w.w, act, y[2], nullptr, cc::BigEpi::none, nullptr));
    CK(cc::dense_big_gemm(w.w, act, y[3], nullptr, cc::BigEpi::round_bf16, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<float> h[4];
    for (int i = 0; i < 4; ++i) {
        h[i].resize(n);
        CK(cudaMemcpy(h[i].data(), y[i], n * 4, cudaMemcpyDeviceToHost));
    }
    const std::size_t d_plain = diff_count(h[0], h[2]), d_round = diff_count(h[1], h[3]);
    std::size_t subnormal = 0;
    for (const float v : h[0]) subnormal += v != 0.0f && std::fabs(v) < 1.17549435e-38f;
    std::printf("  one plane vs three%s: plain %zu, rounded %zu of %zu differ (subnormal outputs %zu)\n",
                out <= 32 ? " (compact)" : "", d_plain, d_round, n, subnormal);
    expect(d_plain == 0 && d_round == 0, "bf16 exact operand one plane bitwise");
    for (auto* p : y) CK(cudaFree(p));
    CK(cudaFree(x)); CK(cudaFree(w.mem));
}

// FAST/TURBO e4m3 x e4m3 GEMM vs the exact nvfp4 big GEMM: relative RMS error (activation e4m3 per row + weight rounded to e4m3).
static void test_f8(std::uint32_t out, std::uint32_t in, std::uint32_t rows, std::mt19937& rng) {
    std::printf("nvfp4 f8 out %u in %u rows %u\n", out, in, rows);
    W w = make_weight(cc::WeightFormat::nvfp4, out, in, rng);
    const std::vector<float> hx = make_x(rows, in, rng);
    float* x = dev(hx);
    float *y0 = nullptr, *y8 = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&y0), static_cast<std::size_t>(rows) * out * 4));
    CK(cudaMalloc(reinterpret_cast<void**>(&y8), static_cast<std::size_t>(rows) * out * 4));
    cc::BigAct a0, a8;
    CK(cc::dense_big_split(x, rows, in, cc::WeightFormat::nvfp4, 1, &a0, nullptr, nullptr, false));
    CK(cc::dense_big_gemm(w.w, a0, y0, nullptr, cc::BigEpi::none, nullptr));
    CK(cc::dense_big_split(x, rows, in, cc::WeightFormat::nvfp4, 1, &a8, nullptr, nullptr, true));
    CK(cc::dense_big_gemm(w.w, a8, y8, nullptr, cc::BigEpi::none, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<float> a(static_cast<std::size_t>(rows) * out), b(a.size());
    CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), y8, b.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { const double d = double(a[i]) - b[i]; num += d * d; den += double(a[i]) * a[i]; }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    std::printf("  f8 rel RMS vs f16 path: %.4f\n", rel);
    {   // clustering: per-output and per-row relative RMS (uniform = precision, a few outliers = bug)
        std::vector<double> cn(out, 0.0), cd(out, 0.0), rn(rows, 0.0), rd(rows, 0.0);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t o = 0; o < out; ++o) {
                const double d = double(a[std::size_t(r) * out + o]) - b[std::size_t(r) * out + o], v = a[std::size_t(r) * out + o];
                cn[o] += d * d; cd[o] += v * v; rn[r] += d * d; rd[r] += v * v;
            }
        auto stat = [](const std::vector<double>& n, const std::vector<double>& d, const char* what) {
            std::vector<double> e(n.size());
            for (std::size_t i = 0; i < n.size(); ++i) e[i] = std::sqrt(n[i] / std::max(d[i], 1e-30));
            std::sort(e.begin(), e.end());
            std::printf("  %s rel RMS: min %.4f p50 %.4f p99 %.4f max %.4f\n", what, e.front(), e[e.size() / 2], e[e.size() * 99 / 100], e.back());
        };
        stat(cn, cd, "per-output");
        stat(rn, rd, "per-row");
    }
    expect(a8.f8 && rel < 0.08, "nvfp4 f8 relative RMS < 0.08");
    CK(cudaFree(x)); CK(cudaFree(y0)); CK(cudaFree(y8)); CK(cudaFree(w.mem));
}

static void test_row_e4m3() {
    if (!cc::dense_big_fast8_supported()) return;
    namespace lp = strix::lowprec;
    namespace pf = strix::core::dense_prefill;
    namespace sf = strix::weight::scalar_float;
    constexpr unsigned m = 133, n = 129, k = 131, input_stride = 134, y_stride = 132;
    constexpr std::size_t packed_stride = pf::row_e4m3_padded_k(k) + 8U;
    constexpr unsigned scale_stride = 2;
    const auto source = [](unsigned rows, bool weight) {
        std::vector<std::uint16_t> values(std::size_t{rows} * input_stride, 0xffc0U);
        for (unsigned r = 0; r < rows; ++r) {
            const int shift = static_cast<int>(r % 4U) - (weight ? 6 : 2);
            for (unsigned c = 0; c < k; ++c) {
                const auto code = static_cast<int>((r + c * 3U) % 7U) - 3;
                const float value = c == 0U ? 448.0F : c == k - 1U ? 1.0625F : static_cast<float>(code);
                values[std::size_t{r} * input_stride + c] = sf::bf16_encode(!weight && r == 0U ? 0.0F : std::ldexp(value, shift));
            }
        }
        return values;
    };
    const auto a = source(m, false), b = source(n, true);
    auto* da = dev(a);
    const auto canonical = lp::pack_row_weights(lp::e4m3_row_weight, std::span<const std::uint16_t>(b), n, k, input_stride);
    auto canonical_view = canonical.view();
    auto* canonical_codes = dev(canonical.codes);
    auto* canonical_scales = dev(canonical.scales);
    canonical_view.data = canonical_codes;
    canonical_view.scales = canonical_scales;
    const auto image = [](unsigned rows) {
        return cc::DenseE4m3Image{
            dev(std::vector<unsigned char>(rows * packed_stride, 0xabU)),
            dev(std::vector<float>(rows * scale_stride, -1.0F)), dev(std::vector<unsigned>{17U}),
            packed_stride, scale_stride * sizeof(float)};
    };
    const auto ai = image(m), bi = image(n);
    CK(cc::dense_big_pack_e4m3_rows(da, input_stride * sizeof(*da), lp::Format::bf16, m, k, ai, nullptr));
    CK(cc::dense_big_repack_e4m3_weights(canonical_view, n, k, bi, nullptr));
    const auto check_pack = [](const auto& host, const auto& packed, bool extreme) {
        const auto rows = host.size() / input_stride;
        std::vector<unsigned char> codes(rows * packed_stride);
        std::vector<float> scales(rows * scale_stride);
        unsigned failed = 0;
        CK(cudaMemcpy(codes.data(), packed.codes, codes.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(scales.data(), packed.scales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&failed, packed.failure, sizeof(failed), cudaMemcpyDeviceToHost));
        bool valid = failed == 0U;
        for (std::size_t r = 0; r < rows; ++r) {
            float mx = 0.0F;
            for (unsigned c = 0; c < k; ++c)
                mx = std::max(mx, std::abs(sf::u2f(std::uint32_t{host[r * input_stride + c]} << 16U)));
            const float scale = mx != 0.0F ? std::max(mx / 448.0F, std::numeric_limits<float>::min()) : 1.0F;
            valid &= scales[r * scale_stride] == scale && scales[r * scale_stride + 1U] == -1.0F;
            for (unsigned pos = 0; pos < packed_stride; ++pos) {
                const unsigned logical = pf::row_e4m3_logical_column(pos);
                const auto value = logical < k ? sf::u2f(std::uint32_t{host[r * input_stride + logical]} << 16U) : 0.0F;
                const unsigned want = pos < packed_stride - 8U ? sf::e4m3_encode(value / scale) : 0xabU;
                valid &= codes[r * packed_stride + pos] == want;
            }
        }
        expect(valid, extreme ? "finite extreme pack and padding" : "row E4M3 codes, scales, ties and padding");
        return scales;
    };
    const auto as = check_pack(a, ai, false), bs = check_pack(b, bi, false);
    const auto resolve = [](lp::Format out, std::string_view id) {
        return lp::Resolution<lp::GemmQContract>{
            {.contract = pf::row_e4m3_contract(out), .identity = id, .matrix = lp::MatrixClass::fp8_e4m3,
             .native_body = true}, lp::Body::native};
    };
    const auto fp32 = resolve(lp::Format::fp32, pf::kRowE4m3F32);
    const auto bf16 = resolve(lp::Format::bf16, pf::kRowE4m3Bf16);
    std::vector<float> fy(m * y_stride, -77.0F);
    std::vector<std::uint16_t> hy(m * y_stride, 0x7777U);
    const std::array outputs{dev(fy), dev(fy), dev(fy)};
    auto* half_output = dev(hy);
    std::array<cc::DenseE4m3Projection, 3> qkv{};
    for (std::size_t i = 0; i < outputs.size(); ++i)
        qkv[i] = {{ai.view(), bi.view(), {outputs[i], y_stride * sizeof(float)}, m, n, k}, ai.failure, bi.failure};
    auto malformed = qkv;
    malformed.back().args.output.row_stride_bytes = sizeof(float);
    expect(cc::dense_big_e4m3_rows(fp32, malformed, nullptr) == cudaErrorInvalidValue, "bad member refuses group");
    CK(cudaMemcpy(fy.data(), outputs.front(), fy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    expect(std::ranges::all_of(fy, [](float v) { return v == -77.0F; }), "group refusal leaves earlier output untouched");
    CK(cc::dense_big_e4m3_rows(fp32, qkv, nullptr));
    const cc::DenseE4m3Projection o{
        {ai.view(), bi.view(), {half_output, y_stride * sizeof(std::uint16_t)}, m, n, k}, ai.failure, bi.failure};
    CK(cc::dense_big_e4m3_rows(bf16, {&o, 1U}, nullptr));
    CK(cudaMemcpy(hy.data(), half_output, hy.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    bool matches = true;
    for (auto* device_y : outputs) {
        CK(cudaMemcpy(fy.data(), device_y, fy.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (unsigned r = 0; r < m; ++r) {
            const float sa = as[r * scale_stride];
            for (unsigned c = 0; c < y_stride; ++c) {
                const auto offset = r * y_stride + c;
                if (c >= n) {
                    matches &= fy[offset] == -77.0F && hy[offset] == 0x7777U;
                    continue;
                }
                const float sb = bs[c * scale_stride];
                double dot = 0.0;
                for (unsigned j = 0; j < k; ++j) {
                    const float av = sf::u2f(std::uint32_t{a[r * input_stride + j]} << 16U);
                    const float bv = sf::u2f(std::uint32_t{b[c * input_stride + j]} << 16U);
                    dot += double{sf::e4m3(sf::e4m3_encode(av / sa))} * sf::e4m3(sf::e4m3_encode(bv / sb));
                }
                const float value = (static_cast<float>(dot) * sa) * sb;
                matches &= fy[offset] == value && hy[offset] == sf::bf16_encode(value);
            }
        }
    }
    expect(matches, "shared A projections, FP32/BF16 output and row canaries");
    auto invalid_a = a;
    invalid_a[0] = 0x7f80U;
    CK(cudaMemcpy(da, invalid_a.data(), invalid_a.size() * sizeof(*da), cudaMemcpyHostToDevice));
    CK(cc::dense_big_pack_e4m3_rows(da, input_stride * sizeof(*da), lp::Format::bf16, m, k, ai, nullptr));
    const std::vector<float> expected = fy;
    CK(cc::dense_big_e4m3_rows(fp32, qkv, nullptr));
    CK(cudaMemcpy(fy.data(), outputs.back(), fy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    expect(fy == expected, "nonfinite pack suppresses every projection store");
    auto extreme = a;
    extreme[0] = 0x0001U;
    extreme[input_stride] = 0x7f7fU;
    CK(cudaMemcpy(da, extreme.data(), extreme.size() * sizeof(*da), cudaMemcpyHostToDevice));
    CK(cc::dense_big_pack_e4m3_rows(da, input_stride * sizeof(*da), lp::Format::bf16, m, k, ai, nullptr));
    (void)check_pack(extreme, ai, true);
    for (auto* y : outputs) CK(cudaFree(y));
    CK(cudaFree(half_output));
    for (const auto& pack : {ai, bi}) {
        CK(cudaFree(pack.codes));
        CK(cudaFree(pack.scales));
        CK(cudaFree(pack.failure));
    }
    CK(cudaFree(da));
    CK(cudaFree(canonical_codes));
    CK(cudaFree(canonical_scales));
}

static void bench(std::mt19937& rng) {
    struct Sh { const char* n; std::uint32_t out, in; };
    const Sh shapes[] = {{"qkv 10240x5120", 10240, 5120}, {"gate 17408x5120", 17408, 5120}, {"down 5120x17408", 5120, 17408}};
    const std::uint32_t rows = 4096;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (auto f : {cc::WeightFormat::bf16, cc::WeightFormat::q8_0, cc::WeightFormat::nvfp4})
        for (const auto& s : shapes) {
            for (int terms : {3, 1, 0}) {
                if (f == cc::WeightFormat::nvfp4 && terms != 3 && terms != 0) continue;
                if (f != cc::WeightFormat::nvfp4 && terms == 0) continue;
                const bool f8 = terms == 0;
                if (f8) terms = 1;
                W w = make_weight(f, s.out, s.in, rng);
                const std::vector<float> hx = make_x(rows, s.in, rng);
                float* x = dev(hx);
                float* y = nullptr;
                CK(cudaMalloc(reinterpret_cast<void**>(&y), static_cast<std::size_t>(rows) * s.out * 4));
                cc::BigAct act;
                CK(cc::dense_big_split(x, rows, s.in, f, terms, &act, nullptr, nullptr, f8));
                CK(cc::dense_big_gemm(w.w, act, y, nullptr, cc::BigEpi::none, nullptr));
                CK(cudaDeviceSynchronize());
                float split_ms = 0, gemm_ms = 0;
                const int reps = 3;
                CK(cudaEventRecord(e0));
                for (int i = 0; i < reps; ++i) CK(cc::dense_big_split(x, rows, s.in, f, terms, &act, nullptr, nullptr, f8));
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&split_ms, e0, e1));
                CK(cudaEventRecord(e0));
                for (int i = 0; i < reps; ++i) CK(cc::dense_big_gemm(w.w, act, y, nullptr, cc::BigEpi::none, nullptr));
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&gemm_ms, e0, e1));
                const double fl = 2.0 * rows * s.out * s.in;
                std::printf("bench %-5s %-16s %s terms %d rows %u: gemm+expand %.3f ms (%.1f TFLOP/s weight-flops, %.1f mma-flops), split %.3f ms\n",
                            f == cc::WeightFormat::bf16 ? "bf16" : f == cc::WeightFormat::q8_0 ? "q8_0" : "nvfp4", s.n, f8 ? "F8" : "  ", f == cc::WeightFormat::nvfp4 ? 1 : terms, rows,
                            gemm_ms / reps, fl / (gemm_ms / reps) / 1e9, fl * (f == cc::WeightFormat::nvfp4 ? 1 : terms) / (gemm_ms / reps) / 1e9, split_ms / reps);
                CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(w.mem));
            }
        }
    if (cc::dense_big_fast8_supported()) {
        namespace lp = strix::lowprec;
        namespace pf = strix::core::dense_prefill;
        constexpr unsigned k = 2304U, n = 3072U;
        const lp::Resolution<lp::GemmQContract> route{
            {.contract = pf::row_e4m3_contract(lp::Format::fp32), .identity = pf::kRowE4m3F32,
             .matrix = lp::MatrixClass::fp8_e4m3, .native_body = true}, lp::Body::native};
        const auto allocate_pack = [](unsigned count) {
            cc::DenseE4m3Image p{};
            p.row_stride_bytes = k;
            p.scale_row_stride_bytes = sizeof(float);
            CK(cudaMalloc(&p.codes, std::size_t{count} * k));
            CK(cudaMalloc(&p.scales, std::size_t{count} * sizeof(float)));
            CK(cudaMalloc(&p.failure, sizeof(unsigned)));
            return p;
        };
        const auto w = allocate_pack(n);
        const auto weight = make_x(n, k, rng);
        const auto canonical = lp::pack_row_weights(lp::e4m3_row_weight, std::span<const float>(weight), n, k);
        auto canonical_view = canonical.view();
        auto* canonical_codes = dev(canonical.codes);
        auto* canonical_scales = dev(canonical.scales);
        canonical_view.data = canonical_codes;
        canonical_view.scales = canonical_scales;
        CK(cc::dense_big_repack_e4m3_weights(canonical_view, n, k, w, nullptr));
        for (unsigned m : {4096U, 8192U}) {
            auto* x = dev(make_x(m, k, rng));
            float* y = nullptr;
            CK(cudaMalloc(&y, std::size_t{m} * n * sizeof(float)));
            const auto a = allocate_pack(m);
            const cc::DenseE4m3Projection proj{
                {a.view(), w.view(), {y, n * sizeof(float)}, m, n, k}, a.failure, w.failure};
            const auto pack = [&] {
                CK(cc::dense_big_pack_e4m3_rows(x, k * sizeof(float), lp::Format::fp32, m, k, a, nullptr));
            };
            const auto gemm = [&] { CK(cc::dense_big_e4m3_rows(route, {&proj, 1U}, nullptr)); };
            const auto time = [&](const auto& enqueue) {
                constexpr unsigned reps = 5U;
                CK(cudaEventRecord(e0));
                for (unsigned rep = 0; rep < reps; ++rep) enqueue();
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float elapsed = 0.0F;
                CK(cudaEventElapsedTime(&elapsed, e0, e1));
                return elapsed / static_cast<float>(reps);
            };
            pack();
            gemm();
            CK(cudaDeviceSynchronize());
            const float pack_ms = time(pack), gemm_ms = time(gemm);
            const float combined_ms = time([&] { pack(); gemm(); });
            std::printf("candidate row-e4m3 M %u N %u K %u pack %.3f ms GEMM %.3f ms combined %.3f ms\n",
                        m, n, k, pack_ms, gemm_ms, combined_ms);
            CK(cudaFree(x));
            CK(cudaFree(y));
            CK(cudaFree(a.codes));
            CK(cudaFree(a.scales));
            CK(cudaFree(a.failure));
        }
        CK(cudaFree(canonical_codes));
        CK(cudaFree(canonical_scales));
        CK(cudaFree(w.codes));
        CK(cudaFree(w.scales));
        CK(cudaFree(w.failure));
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

int main(int argc, char** argv) {
    CK(cudaSetDevice(0));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("device 0: %s cc %d.%d SMs %d\n", p.name, p.major, p.minor, p.multiProcessorCount);
    CK(cc::nvfp4_reserve_workspace(256u << 20));
    std::mt19937 rng(4321);
    const bool bench_only = argc > 1 && std::string(argv[1]) == "--bench-only";
    if (!bench_only) {
        for (auto f : {cc::WeightFormat::bf16, cc::WeightFormat::q8_0, cc::WeightFormat::nvfp4}) {
            test_one(f, 1040, 5120, 300, 3, rng);   // out not a multiple of 128, rows not a multiple of the tile
            test_one(f, 48, 5120, 37, 3, rng);      // tiny out (GDN beta/alpha)
            test_one(f, 5120, 17408, 200, 3, rng);  // down projection
            if (f != cc::WeightFormat::nvfp4) {
                test_one(f, 256, 4096, 130, 2, rng);
                test_one(f, 256, 4096, 130, 1, rng);
            }
        }
        test_exact_operand(3072, 2304, 2048, rng);  // Inkling q / gate class, in % 128 == 0 (two-block units)
        test_exact_operand(2304, 3072, 300, rng);   // o_proj class, ragged rows
        test_exact_operand(1024, 2336, 130, rng);   // in % 128 != 0 (one-block units)
        test_exact_operand(64, 4608, 2048, rng);    // rounded HC down class
        test_exact_operand(32, 2304, 2048, rng);    // key/value taps: three-term compact vs one-plane plain
        test_exact_operand(16, 5120, 65, rng);
        test_f8(1040, 5120, 300, rng);
        test_f8(5120, 17408, 200, rng);
        test_f8(17408, 5120, 4096, rng);
        test_row_e4m3();
        std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    }
    if (bench_only || (argc > 1 && std::string(argv[1]) == "--bench")) bench(rng);
    cc::dense_big_release();
    return g_fail ? 1 : 0;
}
