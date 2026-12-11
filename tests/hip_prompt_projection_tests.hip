// Shared Q8 FP16 prompt projection (src/core/hip_prompt_projection.hip) through its wrapper try_q8_f16, both
// publication modes, against an independent host reference:
//   FP32 publication (round_bf16 off, no bias; the DS41 binding): out = sum_k fp16(d * code) * fp16(x).
//   BF16 publication (round_bf16 on, bias; the Hy4 binding):      out = bf16_rne(sum + bias[c]).
// The reference rounds the operands to FP16 with its own RNE (double arithmetic), sums in double and bounds the FP32
// accumulation error by (K - 1) * 2^-23 * sum |terms| (any order, rounding of the WMMA accumulator unspecified). Shapes cover row tails (not a multiple of the 256-row
// block), output tails (not a multiple of the 128-output tile), padded input / output strides; every padding column
// and every row past `rows` keeps its sentinel. The wrapper refuses a bias without the BF16 publication and a view
// under 256 rows, and then writes nothing.
#include "../src/core/hip_prompt_projection.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

template <class T> struct Device {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Device(const std::vector<T>& host) : n(host.size()) {
        hip_ok(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "allocate");
        hip_ok(hipMemcpy(p, host.data(), n * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    ~Device() { (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    std::vector<T> download() const {
        std::vector<T> host(n);
        hip_ok(hipMemcpy(host.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
        return host;
    }
};

// Round to the nearest FP16 value, ties to even (finite, |x| < 65504): quantum 2^(e - 10) for normals, 2^-24 below.
double round_fp16(double x) {
    if (x == 0.0) return 0.0;
    const double a = std::fabs(x);
    const double q = a >= std::ldexp(1.0, -14) ? std::ldexp(1.0, std::ilogb(a) - 10) : std::ldexp(1.0, -24);
    return std::nearbyint(x / q) * q;  // default rounding mode: to nearest, ties to even
}
// FP16 bits of a value round_fp16 already produced (normal or subnormal, finite).
std::uint16_t fp16_bits(double v) {
    const std::uint16_t sign = v < 0.0 ? 0x8000U : 0U;
    const double a = std::fabs(v);
    if (a == 0.0) return sign;
    if (a < std::ldexp(1.0, -14)) return static_cast<std::uint16_t>(sign | static_cast<unsigned>(std::lround(a / std::ldexp(1.0, -24))));
    const int e = std::ilogb(a);
    const auto mant = static_cast<unsigned>(std::lround((a / std::ldexp(1.0, e) - 1.0) * 1024.0));
    return static_cast<std::uint16_t>(sign | static_cast<unsigned>((e + 15) << 10) | mant);
}
std::uint32_t bits_of(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }
bool bf16_exact(float f) { return (bits_of(f) & 0xFFFFU) == 0U; }
// One BF16 ulp at the magnitude of x (FP32 exponent, 7 mantissa bits).
double bf16_ulp(double x) { return x == 0.0 ? std::ldexp(1.0, -133) : std::ldexp(1.0, std::ilogb(std::fabs(x)) - 7); }

constexpr float kSentinel = -7.25e30F;

struct Shape { std::uint32_t width, outputs, rows, input_stride, output_stride; };

struct Matrix {
    std::vector<std::uint8_t> blocks;  // Q8_0: per output row width / 32 blocks of {FP16 scale, 32 int8 codes}
    std::vector<double> w16;           // reference operands fp16(d * code), row-major outputs x width
};

Matrix make_matrix(std::uint32_t outputs, std::uint32_t width, std::mt19937& rng) {
    Matrix m;
    const std::uint32_t nb = width / 32U;
    m.blocks.resize(std::size_t{outputs} * nb * 34U);
    m.w16.resize(std::size_t{outputs} * width);
    std::uniform_real_distribution<double> scale(0.001, 0.02);
    std::uniform_int_distribution<int> code(-127, 127);
    for (std::uint32_t o = 0; o < outputs; ++o)
        for (std::uint32_t b = 0; b < nb; ++b) {
            const double d = round_fp16(scale(rng));
            std::uint8_t* blk = m.blocks.data() + (std::size_t{o} * nb + b) * 34U;
            const std::uint16_t h = fp16_bits(d);
            std::memcpy(blk, &h, 2);
            for (std::uint32_t j = 0; j < 32U; ++j) {
                const int c = code(rng);
                blk[2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c));
                m.w16[std::size_t{o} * width + b * 32U + j] = round_fp16(d * c);
            }
        }
    return m;
}

void run_shape(const Shape& s, bool bf16, std::mt19937& rng) {
    const std::string tag = std::string(bf16 ? "BF16+bias" : "FP32") + " K" + std::to_string(s.width) + " N" +
                            std::to_string(s.outputs) + " rows " + std::to_string(s.rows);
    const Matrix m = make_matrix(s.outputs, s.width, rng);
    std::uniform_real_distribution<float> xd(-2.0F, 2.0F), bd(-0.5F, 0.5F);
    const std::uint32_t extra_rows = 3U;  // rows past `rows` that must stay untouched
    std::vector<float> x(std::size_t{s.rows} * s.input_stride, 0.0F), bias(s.outputs);
    for (std::uint32_t r = 0; r < s.rows; ++r)
        for (std::uint32_t k = 0; k < s.width; ++k) x[std::size_t{r} * s.input_stride + k] = xd(rng);
    for (auto& b : bias) b = bd(rng);
    std::vector<float> out_init(std::size_t{s.rows + extra_rows} * s.output_stride, kSentinel);
    Device<std::uint8_t> dw(m.blocks);
    Device<float> dx(x), db(bias), dout(out_init);

    strix::core::prompt_projection::Q8Rows v{dw.p, dx.p, dout.p, s.width, s.outputs, s.rows, s.input_stride, s.output_stride};
    if (bf16) {
        v.bias = db.p;
        v.round_bf16 = true;
    }
    const bool taken = strix::core::prompt_projection::try_q8_f16(v, nullptr);
    hip_ok(hipDeviceSynchronize(), "synchronize");
    check(taken, tag + ": admissible view declined");
    if (!taken) return;
    const auto out = dout.download();

    std::size_t bad = 0, unrounded = 0, checked = 0;
    double worst = 0.0;
    for (std::uint32_t r = 0; r < s.rows; ++r) {
        std::vector<double> x16(s.width);
        for (std::uint32_t k = 0; k < s.width; ++k) x16[k] = round_fp16(x[std::size_t{r} * s.input_stride + k]);
        for (std::uint32_t c = 0; c < s.outputs; ++c) {
            double sum = 0.0, mag = 0.0;
            const double* w = m.w16.data() + std::size_t{c} * s.width;
            for (std::uint32_t k = 0; k < s.width; ++k) {
                const double t = w[k] * x16[k];
                sum += t;
                mag += std::fabs(t);
            }
            const double accum = (s.width - 1U) * std::ldexp(1.0, -23) * mag + std::ldexp(1.0, -126);
            const float got = out[std::size_t{r} * s.output_stride + c];
            double ref = sum, tol = accum;
            if (bf16) {
                ref = sum + static_cast<double>(bias[c]);
                // the FP32 sum + bias (one FP32 rounding) then one BF16 rounding
                tol = accum + std::ldexp(std::fabs(ref), -23) + bf16_ulp(std::max(std::fabs(ref), std::fabs(static_cast<double>(got))));
                if (!bf16_exact(got)) ++unrounded;
            } else if (!bf16_exact(got)) {
                ++unrounded;
            }
            const double err = std::fabs(static_cast<double>(got) - ref);
            worst = std::max(worst, err / std::max(tol, 1e-300));
            if (!(err <= tol)) {
                if (bad < 4U)
                    std::fprintf(stderr, "  %s row %u col %u: got %.9g ref %.9g tol %.3g\n", tag.c_str(), r, c,
                                 static_cast<double>(got), ref, tol);
                ++bad;
            }
            ++checked;
        }
        for (std::uint32_t c = s.outputs; c < s.output_stride; ++c)
            check(bits_of(out[std::size_t{r} * s.output_stride + c]) == bits_of(kSentinel), tag + ": padding column written");
    }
    for (std::uint32_t r = s.rows; r < s.rows + extra_rows; ++r)
        for (std::uint32_t c = 0; c < s.output_stride; ++c)
            if (bits_of(out[std::size_t{r} * s.output_stride + c]) != bits_of(kSentinel)) {
                check(false, tag + ": row past the view written");
                r = s.rows + extra_rows;
                break;
            }
    check(bad == 0U, tag + ": " + std::to_string(bad) + " of " + std::to_string(checked) + " outputs outside the reference bound");
    if (bf16) check(unrounded == 0U, tag + ": " + std::to_string(unrounded) + " outputs not BF16 values (publication mode)");
    else check(unrounded * 2U > checked, tag + ": FP32 publication looks BF16-rounded (" + std::to_string(unrounded) + " unrounded)");
    std::printf("%s: %zu outputs, worst err/bound %.3f, %s\n", tag.c_str(), checked, worst, bad == 0U ? "ok" : "FAIL");
}

void refusals(std::mt19937& rng) {
    const Shape s{256U, 128U, 256U, 256U, 128U};
    const Matrix m = make_matrix(s.outputs, s.width, rng);
    std::vector<float> x(std::size_t{s.rows} * s.input_stride, 1.0F), bias(s.outputs, 0.25F);
    std::vector<float> out_init(std::size_t{s.rows} * s.output_stride, kSentinel);
    Device<std::uint8_t> dw(m.blocks);
    Device<float> dx(x), db(bias), dout(out_init);
    namespace pp = strix::core::prompt_projection;

    pp::Q8Rows bias_fp32{dw.p, dx.p, dout.p, s.width, s.outputs, s.rows, s.input_stride, s.output_stride};
    bias_fp32.bias = db.p;
    check(!pp::supports_q8_f16(bias_fp32), "bias without the BF16 publication: supports_q8_f16 refuses");
    check(!pp::try_q8_f16(bias_fp32, nullptr), "bias without the BF16 publication: try_q8_f16 declines");
    pp::Q8Rows short_view{dw.p, dx.p, dout.p, s.width, s.outputs, 255U, s.input_stride, s.output_stride};
    check(!pp::try_q8_f16(short_view, nullptr), "view under 256 rows declined");
    hip_ok(hipDeviceSynchronize(), "synchronize");
    const auto out = dout.download();
    check(std::all_of(out.begin(), out.end(), [](float f) { return bits_of(f) == bits_of(kSentinel); }),
          "declined views enqueue nothing");
}

// A pinned caller (min_rows = 1: strix/prefill_dense_plan.hpp prompt_route_pin) runs the tile on calls of any rows.
// Each output row is its own FP16 chain over K: rows [r0, r0 + n) of one 300-row call and the same rows run as their
// own short call (1, 8, 37 and 255 rows, at offsets inside a tile and across the tile boundary) carry the same bits.
// This is what makes a continuation piece (or any other cut of a pinned prompt) bitwise the uncached whole prompt.
void pinned_rows(std::mt19937& rng) {
    namespace pp = strix::core::prompt_projection;
    const Shape s{576U, 136U, 300U, 576U, 136U};
    const Matrix m = make_matrix(s.outputs, s.width, rng);
    std::uniform_real_distribution<float> xd(-2.0F, 2.0F);
    std::vector<float> x(std::size_t{s.rows} * s.input_stride, 0.0F);
    for (auto& v : x) v = xd(rng);
    Device<std::uint8_t> dw(m.blocks);
    Device<float> dx(x);
    Device<float> whole_out(std::vector<float>(std::size_t{s.rows} * s.output_stride, kSentinel));
    const pp::Q8Rows whole{dw.p, dx.p, whole_out.p, s.width, s.outputs, s.rows, s.input_stride, s.output_stride};
    check(pp::try_q8_f16(whole, nullptr), "pinned: the 300-row call");
    hip_ok(hipDeviceSynchronize(), "synchronize");
    const auto ref = whole_out.download();
    const std::uint32_t cuts[][2] = {{0U, 1U}, {7U, 8U}, {219U, 37U}, {256U, 37U}, {45U, 255U}};
    for (const auto& cut : cuts) {
        const std::uint32_t r0 = cut[0], n = cut[1];
        Device<float> out(std::vector<float>(std::size_t{n} * s.output_stride, kSentinel));
        const pp::Q8Rows piece{dw.p, dx.p + std::size_t{r0} * s.input_stride, out.p, s.width, s.outputs, n, s.input_stride,
                               s.output_stride};
        check(!pp::try_q8_f16(piece, nullptr), "unpinned: a short call is declined");
        check(pp::try_q8_f16(piece, nullptr, 1U), "pinned: a short call is taken");
        hip_ok(hipDeviceSynchronize(), "synchronize");
        const auto got = out.download();
        std::size_t bad = 0;
        for (std::uint32_t r = 0; r < n; ++r)
            for (std::uint32_t c = 0; c < s.outputs; ++c)
                bad += bits_of(got[std::size_t{r} * s.output_stride + c]) !=
                       bits_of(ref[std::size_t{r0 + r} * s.output_stride + c]);
        check(bad == 0U, "pinned rows " + std::to_string(r0) + "+" + std::to_string(n) + ": bits differ from the 300-row call");
    }
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(0x5153A3U);
        {
            // A device the tile refuses (hip::arch rdna3_refusal) declines every view: SKIP, not a pass.
            alignas(16) static float probe_x[256 * 64] = {};
            static float probe_out[256 * 64] = {};
            alignas(4) static std::uint8_t probe_w[64 * 2 * 34] = {};
            const strix::core::prompt_projection::Q8Rows probe{probe_w, probe_x, probe_out, 64U, 64U, 256U, 64U, 64U};
            if (!strix::core::prompt_projection::supports_q8_f16(probe)) {
                std::printf("prompt projection wrapper: SKIP (the device declines the Q8 FP16 tile)\n");
                return 0;
            }
        }
        refusals(rng);
        pinned_rows(rng);
        const Shape shapes[] = {
            {256U, 200U, 293U, 260U, 208U},   // row tail 37, output tail 72, padded strides
            {576U, 384U, 512U, 576U, 384U},   // whole blocks, K not a multiple of 128
            {1536U, 136U, 300U, 1540U, 140U}, // wide K, output tail 8, padded strides
        };
        for (const auto& s : shapes) {
            run_shape(s, false, rng);
            run_shape(s, true, rng);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prompt projection wrapper: FP32 and BF16+bias publication, tails, strides, refusals, pinned rows PASS\n");
    return 0;
}
