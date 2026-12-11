// Prefill wide HC kernels: every projection/output kernel form against the reference forms
// (projection kernel 0, output kernel 0) on the same inputs, bitwise over every written byte
// (low values, injection, output) plus guard bytes, for BF16 and FP32 outputs, several row counts
// and input flavors. STRIX_HC_WIDE_BENCH=1 adds per-kernel timings at 2048 rows. --prompt-geometry runs only the
// WMMA forms on the prompt-only geometry (hidden 2048, 4 streams, rank 256) against a host FP64 reference.
#include "strix/hip_hc_wide_rows_tests.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "core/hc_prefill_down.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/env_flags.hpp"
#include "strix/moe_routed_merge.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include "strix/levers.hpp"

namespace {
void check(hipError_t e, const char* text) {
    if (e != hipSuccess) throw std::runtime_error(std::string(text) + ": " + hipGetErrorString(e));
}
struct Buffer {
    void* p = nullptr;
    std::size_t n = 0;
    explicit Buffer(std::size_t bytes) : n(bytes) { check(hipMalloc(&p, bytes), "allocate"); }
    ~Buffer() { if (p) static_cast<void>(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    template <class T> void upload(const std::vector<T>& v) { check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload"); }
    std::vector<unsigned char> download() const {
        std::vector<unsigned char> v(n);
        check(hipMemcpy(v.data(), p, n, hipMemcpyDeviceToHost), "download");
        return v;
    }
};
constexpr std::uint32_t kHidden = 2560U, kStreams = 4U, kRank = 320U, kWidth = kHidden * kStreams;
// Row strides with padding (the engine's rows are one stride apart, not packed).
constexpr std::uint64_t kNormalizedStride = (kWidth + kRank + 64U) * 4U, kInjectionStride = 64U;

std::vector<std::uint8_t> q8_weights(std::uint32_t rows, std::uint32_t width, unsigned flavor, std::mt19937& rng) {
    std::vector<std::uint8_t> w(static_cast<std::size_t>(rows) * (width / 32U) * 34U);
    std::uniform_int_distribution<int> code(-128, 127), mant(0, 1023), ex(9, 13);
    constexpr std::array<std::uint16_t, 8> special{0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x3c00};
    for (std::size_t b = 0; b < w.size() / 34U; ++b) {
        std::uint16_t scale = static_cast<std::uint16_t>((static_cast<unsigned>(ex(rng)) << 10U) | static_cast<unsigned>(mant(rng)) | (rng() & 1U ? 0x8000U : 0U));
        if (flavor == 1U && b % 7U == 3U) scale = special[(b / 7U) % special.size()];
        constexpr std::array<std::uint16_t, 6> nonfinite{0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x7d55, 0x0000};
        if (flavor == 3U && b % 11U == 4U) scale = nonfinite[(b / 11U) % nonfinite.size()];
        // Normalized N(0,1) inputs with model-like small projection weights and
        // nonsaturated low/output gates. Synthetic distribution, not captured data.
        if (flavor == 4U) scale = static_cast<std::uint16_t>(((width == kRank ? 6U : 2U) << 10U) |
            static_cast<unsigned>(mant(rng)) | (rng() & 1U ? 0x8000U : 0U));
        w[b * 34U] = static_cast<std::uint8_t>(scale & 255U);
        w[b * 34U + 1U] = static_cast<std::uint8_t>(scale >> 8U);
        for (unsigned k = 0; k < 32U; ++k) w[b * 34U + 2U + k] = static_cast<std::uint8_t>(code(rng));
    }
    return w;
}

struct Fixture {
    std::uint32_t rows;
    bool bf16;
    std::uint64_t output_stride;
    Buffer normalized, injection, output, down, inject, up;
    std::vector<unsigned char> normalized_host;
    mutable std::uint64_t low_generation = 0;
    Fixture(std::uint32_t r, bool bf, unsigned flavor, std::uint32_t seed)
        : rows(r), bf16(bf), output_stride((kHidden + 32U) * (bf ? 2U : 4U)),
          normalized(static_cast<std::size_t>(r) * kNormalizedStride), injection(static_cast<std::size_t>(r) * kInjectionStride),
          output(static_cast<std::size_t>(r) * output_stride), down(static_cast<std::size_t>(kRank) * (kWidth / 32U) * 34U),
          inject(static_cast<std::size_t>(kStreams) * kWidth * 4U), up(static_cast<std::size_t>(kStreams) * kHidden * (kRank / 32U) * 34U) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<float> x(static_cast<std::size_t>(r) * kNormalizedStride / 4U, 0.0F);
        constexpr std::array<std::uint32_t, 8> bits{0U, 0x80000000U, 1U, 0x80000001U, 0x00800000U, 0x80800000U, 0x3f800000U, 0x42f00000U};
        for (std::uint32_t row = 0; row < r; ++row)
            for (std::uint32_t i = 0; i < kWidth; ++i) {
                float v = normal(rng);
                if (flavor == 1U && (i * 7U + row) % 97U == 5U) v = std::bit_cast<float>(bits[(i + row) % bits.size()]);
                constexpr std::array<std::uint32_t, 4> nonfinite{0x7f800000U, 0xff800000U, 0x7fc00001U, 0xffa00000U};
                if (flavor == 3U && (i * 13U + row) % 4099U == 17U) v = std::bit_cast<float>(nonfinite[(i + row) % nonfinite.size()]);
                if (flavor == 2U) v *= (i % 640U < 4U) ? 300.0F : 1.0F;  // outlier channels
                x[static_cast<std::size_t>(row) * kNormalizedStride / 4U + i] = v;
            }
        normalized.upload(x);
        normalized_host = normalized.download();
        down.upload(q8_weights(kRank, kWidth, flavor, rng));
        up.upload(q8_weights(kStreams * kHidden, kRank, flavor, rng));
        std::vector<float> w(static_cast<std::size_t>(kStreams) * kWidth);
        for (auto& v : w) v = normal(rng) * 1e-3F;
        inject.upload(w);
    }
    strix::testing::WideHyperRowsTestViews views() const {
        strix::testing::WideHyperRowsTestViews v;
        v.normalized = static_cast<float*>(normalized.p); v.normalized_stride = kNormalizedStride;
        v.injection = static_cast<float*>(injection.p); v.injection_stride = kInjectionStride;
        v.output = output.p; v.output_stride = output_stride;
        v.rows = rows; v.down = down.p; v.inject = inject.p; v.up = up.p;
        v.low_generation = &low_generation;
        return v;
    }
    // Poisons everything the kernels may write (lows, injection, output, padding) and restores the inputs.
    void reset(unsigned char poison) {
        normalized.upload(normalized_host);
        std::vector<unsigned char> n = normalized_host;
        for (std::uint32_t row = 0; row < rows; ++row)
            std::memset(n.data() + row * kNormalizedStride + kWidth * 4U, poison, kNormalizedStride - kWidth * 4U);
        normalized.upload(n);
        check(hipMemset(injection.p, poison, injection.n), "poison injection");
        check(hipMemset(output.p, poison, output.n), "poison output");
        check(hipDeviceSynchronize(), "poison drain");  // the test stream does not wait for the null stream
    }
    std::vector<unsigned char> written() const {
        auto a = normalized.download(), b = injection.download(), c = output.download();
        a.insert(a.end(), b.begin(), b.end());
        a.insert(a.end(), c.begin(), c.end());
        return a;
    }
};

strix::HipHyperMixLauncherConfig config(bool bf16) {
    strix::HipHyperMixLauncherConfig c;
    c.hidden_size = kHidden; c.hc_count = kStreams; c.lowrank = kRank; c.rms_epsilon = 1e-6F;
    c.parallel = true; c.splitk_projection = true; c.lane_chain_output = true;
    c.activation = bf16 ? strix::HipActivationStorage::bf16 : strix::HipActivationStorage::fp32;
    return c;
}

void check_down_i8(unsigned rows, hipStream_t stream) {
    namespace hc = strix::core::hc;
    constexpr unsigned stages = kWidth / 32U;
    Fixture f(rows, true, 4U, 5823U);
    f.reset(0xa5U);
    std::vector<float> raw(std::uint64_t{rows} * kWidth);
    for (unsigned r = 0; r < rows; ++r)
        std::memcpy(raw.data() + std::uint64_t{r} * kWidth, f.normalized_host.data() + r * kNormalizedStride,
            kWidth * sizeof(float));
    // Include a zero group and a group too small to scale, across a row tail.
    std::fill_n(raw.end() - kWidth, 32, 0.0F);
    std::fill_n(raw.end() - kWidth + 32, 32, 0x1p-130F);
    Buffer input(raw.size() * sizeof(float)), norm(kWidth * sizeof(float));
    Buffer codes((std::uint64_t{rows} + 1U) * kWidth), deltas((std::uint64_t{rows} + 1U) * stages * sizeof(float));
    Buffer bank_codes(kRank * kWidth), bank_scales(kRank * stages * sizeof(float));
    input.upload(raw);
    norm.upload(std::vector<float>(kWidth, 1.0F));
    check(hipMemset(codes.p, 0xa5, codes.n), "poison HC INT8 codes");
    check(hipMemset(deltas.p, 0xa5, deltas.n), "poison HC INT8 deltas");
    check(hipDeviceSynchronize(), "HC INT8 fixture setup");
    strix::testing::enqueue_wide_hyper_down_i8_test(config(true), f.views(), static_cast<const float*>(input.p),
        static_cast<const float*>(norm.p), static_cast<std::int8_t*>(codes.p), static_cast<float*>(deltas.p),
        static_cast<std::int8_t*>(bank_codes.p), static_cast<float*>(bank_scales.p), stream);
    check(hipStreamSynchronize(stream), "HC INT8 fixture execution");
    const auto norm_bytes = f.normalized.download(), d = deltas.download(), q = codes.download();
    const auto w = f.down.download(), packed = bank_codes.download(), scales = bank_scales.download();
    const auto float_at = [](const auto& bytes, std::uint64_t at) {
        float value;
        std::memcpy(&value, bytes.data() + at, sizeof(value));
        return value;
    };
    unsigned mismatches = 0;
    for (unsigned r : {0U, 15U, 16U, rows - 1U}) {
        const auto row = r * kNormalizedStride;
        for (unsigned stage = 0; stage < stages; ++stage) {
            float max_value = 0.0F;
            for (unsigned k = 0; k < 32U; ++k)
                max_value = std::max(max_value, std::fabs(float_at(norm_bytes, row + (stage * 32U + k) * sizeof(float))));
            const float scale = hc::down_i8_scale(max_value);
            const auto block = std::uint64_t{r} * stages + stage;
            mismatches += float_at(d, block * sizeof(float)) != scale;
            for (unsigned k = 0; k < 32U; ++k) {
                const float val = float_at(norm_bytes, row + (stage * 32U + k) * sizeof(float));
                mismatches += q[block * 32U + k] != static_cast<std::uint8_t>(hc::down_i8_code(std::nearbyint(val / scale)));
            }
        }
        for (unsigned col : {0U, 15U, 16U, kRank - 1U}) {
            float acc = 0.0F;
            for (unsigned stage = 0; stage < stages; ++stage) {
                const auto block = std::uint64_t{col} * stages + stage;
                const auto bank = std::uint64_t{stage} * kRank + col;
                const auto bits = static_cast<std::uint16_t>(w[34U * block] | (w[34U * block + 1U] << 8U));
                const float scale = strix::numeric::f16_bits::f16_bits_to_f32(bits);
                mismatches += float_at(scales, bank * sizeof(float)) != scale;
                int dot = 0;
                for (unsigned k = 0; k < 32U; ++k) {
                    const auto weight = w[34U * block + 2U + k];
                    mismatches += packed[32U * bank + k] != weight;
                    dot += std::bit_cast<std::int8_t>(q[std::uint64_t{r} * kWidth + stage * 32U + k]) *
                        std::bit_cast<std::int8_t>(weight);
                }
                acc = std::fma(float_at(d, (std::uint64_t{r} * stages + stage) * sizeof(float)) * scale,
                    static_cast<float>(dot), acc);
            }
            const float x = acc / kStreams;
            const float ref = x / (1.0F + std::exp(-x));
            const float got = float_at(norm_bytes, row + (kWidth + col) * sizeof(float));
            mismatches += !(std::fabs(got - ref) <= 2e-6F * (1.0F + std::fabs(ref)));
        }
        for (std::uint64_t at = row + (kWidth + kRank) * sizeof(float); at < row + kNormalizedStride; ++at)
            mismatches += norm_bytes[at] != 0xa5U;
    }
    for (std::size_t i = std::size_t{rows} * kWidth; i < q.size(); ++i) mismatches += q[i] != 0xa5U;
    for (std::size_t i = std::size_t{rows} * stages * sizeof(float); i < d.size(); ++i) mismatches += d[i] != 0xa5U;
    if (mismatches) throw std::runtime_error("HC down INT8 oracle mismatch count " + std::to_string(mismatches));
    std::cout << "HC down INT8 oracle passed rows=" << rows << '\n';
}

void compare(std::uint32_t rows, bool bf16, unsigned flavor, unsigned projection, unsigned output, hipStream_t stream,
    unsigned ref_projection = 0U, unsigned ref_output = 0U) {
    Fixture f(rows, bf16, flavor, 1234U + rows + flavor * 17U + (bf16 ? 1U : 0U));
    const auto c = config(bf16);
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), ref_projection, ref_output, stream);
    check(hipStreamSynchronize(stream), "reference");
    const auto expected = f.written();
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), projection, output, stream);
    check(hipStreamSynchronize(stream), "candidate");
    const auto actual = f.written();
    std::size_t differ = 0, first = 0;
    const bool out16_tail = projection == 4U && output == 14U;
    const bool poison_tail = out16_tail && strix::envcfg::flag("STRIX_QPF2K_HC_LOW32_POISON", false);
    const bool omit_tail = out16_tail && !strix::envcfg::flag("STRIX_QPF2K_HC_LOW32", false) &&
        !strix::envcfg::flag("STRIX_QPF2K_HC_CHECK", false);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto column = i % kNormalizedStride;
        const bool tail = i < f.normalized.n && column >= kWidth * 4U && column < (kWidth + kRank) * 4U;
        const auto want = tail && poison_tail ? 0xffU : tail && omit_tail ? 0xa5U : expected[i];
        if (want != actual[i]) { if (!differ) first = i; ++differ; }
    }
    std::cout << "rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << " projection " << projection << " output "
              << output << ": " << expected.size() << " bytes, differ " << differ << '\n';
    if (differ) throw std::runtime_error("wide HC kernels differ from the reference forms at byte " + std::to_string(first));
}

// Fast profile kernels (2/2): not bitwise; error of the low values, injection and output against the
// reference forms relative to the RMS of the reference values, and every padding byte untouched.
float to_float(const unsigned char* p, bool bf16) {
    if (!bf16) { float v; std::memcpy(&v, p, 4); return v; }
    std::uint16_t b; std::memcpy(&b, p, 2);
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}
void compare_fast(std::uint32_t rows, bool bf16, unsigned flavor, hipStream_t stream, unsigned output = 2U) {
    Fixture f(rows, bf16, flavor, 1234U + rows + flavor * 17U + (bf16 ? 1U : 0U));
    const auto c = config(bf16);
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 0U, 0U, stream);
    check(hipStreamSynchronize(stream), "reference");
    const auto en = f.normalized.download(), ei = f.injection.download(), eo = f.output.download();
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, output, stream);
    check(hipStreamSynchronize(stream), "candidate");
    const auto an = f.normalized.download(), ai = f.injection.download(), ao = f.output.download();
    struct Err { double sq = 0, ref = 0, max = 0; std::size_t n = 0, nonfinite = 0; };
    const auto add = [](Err& e, float ref, float got) {
        if (!std::isfinite(got) || !std::isfinite(ref)) { ++e.nonfinite; return; }
        const double d = static_cast<double>(got) - ref;
        e.sq += d * d; e.ref += static_cast<double>(ref) * ref; e.max = std::max(e.max, std::abs(d)); ++e.n;
    };
    Err low, inj, out;
    std::size_t pad = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * kNormalizedStride;
        for (std::uint32_t k = 0; k < kRank; ++k)
            add(low, to_float(&en[base + (kWidth + k) * 4U], false), to_float(&an[base + (kWidth + k) * 4U], false));
        for (std::size_t b = base + (kWidth + kRank) * 4U; b < base + kNormalizedStride; ++b) pad += an[b] != en[b];
        for (std::uint32_t s = 0; s < kStreams; ++s)
            add(inj, to_float(&ei[r * kInjectionStride + s * 4U], false), to_float(&ai[r * kInjectionStride + s * 4U], false));
        for (std::size_t b = r * kInjectionStride + kStreams * 4U; b < (r + 1U) * kInjectionStride; ++b) pad += ai[b] != ei[b];
        const std::size_t e = bf16 ? 2U : 4U;
        for (std::uint32_t h = 0; h < kHidden; ++h)
            add(out, to_float(&eo[r * f.output_stride + h * e], bf16), to_float(&ao[r * f.output_stride + h * e], bf16));
        for (std::size_t b = r * f.output_stride + kHidden * e; b < (r + 1U) * f.output_stride; ++b) pad += ao[b] != eo[b];
    }
    const auto rel = [](const Err& e) { return e.ref > 0 ? std::sqrt(e.sq / e.ref) : std::sqrt(e.sq); };
    const auto rms = [](const Err& e) { return e.n ? std::sqrt(e.ref / static_cast<double>(e.n)) : 0.0; };
    std::cout << "fast rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << " output " << output << ": low rel " << rel(low) << " max "
              << low.max / rms(low) << " | injection rel " << rel(inj) << " max " << inj.max / rms(inj) << " | output rel " << rel(out)
              << " max " << out.max / rms(out) << " | nonfinite " << low.nonfinite + inj.nonfinite + out.nonfinite << " padding " << pad << '\n';
    if (pad || low.nonfinite + inj.nonfinite + out.nonfinite || rel(low) > 2e-2 || rel(inj) > 2e-2 || rel(out) > 2e-2)
        throw std::runtime_error("fast HC kernels outside the error bound or touched padding");
}

// FP16-input projection (the fast-profile norm's FP16 rows): low values and output bitwise equal to the FP32-input
// form (same RNE operands), injection within the FP16-input error; also run at 8192 rows (largest tiled block).
void compare_half(std::uint32_t rows, bool bf16, unsigned flavor, hipStream_t stream) {
    Fixture f(rows, bf16, flavor, 4321U + rows + flavor);
    const auto c = config(bf16);
    constexpr std::uint32_t pitch = kWidth + 64U;  // the engine's padded FP16 row pitch
    std::vector<_Float16> half(static_cast<std::size_t>(rows) * pitch);
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t i = 0; i < kWidth; ++i) {
            float v;
            std::memcpy(&v, &f.normalized_host[static_cast<std::size_t>(r) * kNormalizedStride + i * 4U], 4);
            half[static_cast<std::size_t>(r) * pitch + i] = static_cast<_Float16>(v);
        }
    Buffer h(half.size() * 2U);
    h.upload(half);
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, 1U, stream);
    check(hipStreamSynchronize(stream), "fp32-input form");
    const auto en = f.normalized.download(), ei = f.injection.download(), eo = f.output.download();
    f.reset(0xa5);
    auto v = f.views();
    v.normalized16 = h.p;
    v.normalized16_pitch = pitch;
    strix::testing::enqueue_wide_hyper_rows_test(c, v, 2U, 1U, stream);
    check(hipStreamSynchronize(stream), "fp16-input form");
    const auto an = f.normalized.download(), ai = f.injection.download(), ao = f.output.download();
    std::size_t differ = 0;
    for (std::size_t i = 0; i < en.size(); ++i) differ += en[i] != an[i];
    for (std::size_t i = 0; i < eo.size(); ++i) differ += eo[i] != ao[i];
    double sq = 0, ref = 0;
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t k = 0; k < kStreams; ++k) {
            float a, b;
            std::memcpy(&a, &ei[r * kInjectionStride + k * 4U], 4); std::memcpy(&b, &ai[r * kInjectionStride + k * 4U], 4);
            sq += (static_cast<double>(b) - a) * (static_cast<double>(b) - a); ref += static_cast<double>(a) * a;
        }
    const double rel = std::sqrt(sq / ref);
    std::cout << "half rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << ": low/output bytes differ " << differ
              << ", injection rel vs fp32-input " << rel << '\n';
    if (differ || !(rel < 1e-4)) throw std::runtime_error("FP16-input HC projection differs from the FP32-input form");
    // FP16-only rows (STRIX_HCW_NORM16=2): the FP32 normalized values are NaN, so any read of them would show; low values and
    // injection equal the FP16-input run, the output differs only by the FP16 rounding of the mix's normalized values.
    {
        std::vector<unsigned char> poisoned = f.normalized_host;
        const float nan = std::bit_cast<float>(0x7fc00000U);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t i = 0; i < kWidth; ++i) std::memcpy(&poisoned[static_cast<std::size_t>(r) * kNormalizedStride + i * 4U], &nan, 4);
        f.normalized.upload(poisoned);
        check(hipMemset(f.injection.p, 0xa5, f.injection.n), "poison injection");
        check(hipMemset(f.output.p, 0xa5, f.output.n), "poison output");
        check(hipDeviceSynchronize(), "poison drain");
        v.normalized16_only = true;
        strix::testing::enqueue_wide_hyper_rows_test(c, v, 2U, 1U, stream);
        check(hipStreamSynchronize(stream), "fp16-only form");
        const auto bn = f.normalized.download(), bi = f.injection.download(), bo = f.output.download();
        std::size_t low_differ = 0, injection_differ = 0, nonfinite = 0;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t b = static_cast<std::size_t>(r) * kNormalizedStride + kWidth * 4U; b < static_cast<std::size_t>(r) * kNormalizedStride + (kWidth + kRank) * 4U; ++b)
                low_differ += bn[b] != an[b];
        for (std::size_t b = 0; b < bi.size(); ++b) injection_differ += bi[b] != ai[b];
        double osq = 0, oref = 0;
        const std::size_t e = bf16 ? 2U : 4U;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t k = 0; k < kHidden; ++k) {
                const float x = to_float(&ao[r * f.output_stride + k * e], bf16), y = to_float(&bo[r * f.output_stride + k * e], bf16);
                if (!std::isfinite(y)) { ++nonfinite; continue; }
                osq += (static_cast<double>(y) - x) * (static_cast<double>(y) - x); oref += static_cast<double>(x) * x;
            }
        const double orel = std::sqrt(osq / oref);
        std::cout << "  fp16-only rows: low bytes differ " << low_differ << ", injection bytes differ " << injection_differ
                  << ", nonfinite outputs " << nonfinite << ", output rel vs fp16-input " << orel << '\n';
        if (low_differ || injection_differ || nonfinite || !(orel < 2e-3))
            throw std::runtime_error("FP16-only HC rows differ from the FP16-input form beyond the mix rounding");
    }
}

// STRIX_QPF2K_HC folded inject (+ combine) + norm against the window kernel (tile by tile), every written byte: streams
// (in place and separate), normalized rows, combined rows; BF16 inputs with edge values (zeros, denormals, large, ties).
void compare_inject_norm(std::uint32_t rows, bool combine, bool in_place, unsigned flavor, hipStream_t stream,
    const strix::HipHyperMixLauncherConfig& geometry = config(true), bool down_i8 = false) {
    const auto hidden_size = geometry.hidden_size, streams = geometry.hc_count;
    const auto width = hidden_size * streams;
    std::mt19937 rng(777U + rows + (combine ? 1U : 0U) + (in_place ? 2U : 0U) + flavor * 5U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto bf16 = [](float v) {
        std::uint32_t b;
        std::memcpy(&b, &v, 4);
        return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U);
    };
    constexpr std::array<std::uint16_t, 8> edge{0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x7f7f, 0x3f80, 0xbf80};
    const auto value = [&](std::size_t i) {
        if (flavor == 1U && i % 61U == 7U) return edge[(i / 61U) % edge.size()];
        constexpr std::array<std::uint16_t, 5> nonfinite{0x7f80, 0xff80, 0x7fc0, 0x7f81, 0xffc1};
        if (flavor == 3U && i % 4093U == 11U) return nonfinite[(i / 4093U) % nonfinite.size()];
        // RNE boundaries: values whose FP32 inject result lands near a BF16 tie.
        if (flavor == 1U && i % 61U == 9U) return static_cast<std::uint16_t>(0x3f80U + (i % 3U));
        float v = normal(rng);
        if (flavor == 2U && i % 640U < 3U) v *= 500.0F;
        return bf16(v);
    };
    const std::uint64_t hs = (width + 64U) * 2ULL, ds = (hidden_size + 32U) * 2ULL, gs = 32U,
        ns = (width + geometry.lowrank + 64U) * 4ULL;
    std::vector<std::uint16_t> hyper(rows * hs / 2U), hidden(rows * ds / 2U), routed(rows * ds / 2U);
    for (std::size_t i = 0; i < hyper.size(); ++i) hyper[i] = value(i);
    for (std::size_t i = 0; i < hidden.size(); ++i) { hidden[i] = value(i + 3U); routed[i] = value(i + 11U); }
    if (flavor == 4U) {
        // Exact BF16 halfway cases of both parities: gate 1, hyper in {+-1, +-(1 + 2^-7)} (even / odd BF16 mantissa),
        // hidden = +-2^-8 = half an ULP at 1 (combine: shared +-1 / +-(1 + 2^-7), routed +-2^-8 gives the same ties in the
        // combined row; the inject then adds a combined value to the hyper value).
        constexpr std::array<std::uint16_t, 4> base{0x3f80, 0x3f81, 0xbf80, 0xbf81};
        constexpr std::array<std::uint16_t, 2> half{0x3b80, 0xbb80};
        for (std::size_t i = 0; i < hyper.size(); ++i) hyper[i] = base[(i * 7U) % 4U];
        for (std::size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] = combine ? base[(i * 5U) % 4U] : half[(i / 3U) % 2U];
            routed[i] = half[(i / 5U) % 2U];
        }
    }
    std::vector<float> gates(rows * gs / 4U), norm(width);
    for (auto& g : gates) g = flavor == 4U ? 1.0F : 2.0F / (1.0F + std::exp(-normal(rng)));
    for (auto& w : norm) w = 1.0F + 0.1F * normal(rng);
    if (flavor == 1U) { gates[0] = 0.0F; gates[1] = -0.0F; norm[5] = 0.0F; }
    if (flavor == 3U) {
        // Non-finite gates and norm weights (BF16 Inf / NaN inputs come from value()).
        gates[2] = std::bit_cast<float>(0x7f800000U); gates[5] = std::bit_cast<float>(0x7fc00003U); gates[9] = std::bit_cast<float>(0xff800000U);
        norm[7] = std::bit_cast<float>(0x7fc00000U); norm[300] = std::bit_cast<float>(0xff800000U);
    }
    Buffer bh(hyper.size() * 2U), bs(hyper.size() * 2U), bd(hidden.size() * 2U), br(routed.size() * 2U), bg(gates.size() * 4U),
        bc(hidden.size() * 2U), bn(static_cast<std::size_t>(rows) * ns), bw(norm.size() * 4U);
    const auto code_bytes = static_cast<std::size_t>(rows) * width;
    Buffer codes(down_i8 ? code_bytes : 1U), deltas(down_i8 ? code_bytes / 32U * sizeof(float) : 1U);
    bg.upload(gates);
    bw.upload(norm);
    const auto run = [&](bool reference) {
        bh.upload(hyper);
        bd.upload(hidden);
        br.upload(routed);
        check(hipMemset(bs.p, 0xa5, bs.n), "poison");
        check(hipMemset(bc.p, 0xa5, bc.n), "poison");
        check(hipMemset(bn.p, 0xa5, bn.n), "poison");
        if (down_i8) {
            const int poison = reference ? 0xa5 : 0x5a;
            check(hipMemset(codes.p, poison, codes.n), "poison HC codes");
            check(hipMemset(deltas.p, poison, deltas.n), "poison HC scales");
        }
        // The test stream is non-blocking: it does not wait for null-stream memsets, so drain them first.
        check(hipDeviceSynchronize(), "poison drain");
        strix::testing::Qpf2kInjectNormTestViews v;
        v.hyper = bh.p; v.hyper_stride = hs;
        v.streams = in_place ? bh.p : bs.p; v.streams_stride = hs;
        // In place: the streams replace their input and the combined row its shared input (the arena's layout).
        v.hidden = bd.p; v.hidden_stride = ds;
        if (combine) { v.routed = br.p; v.routed_stride = ds; v.combined = in_place ? bd.p : bc.p; v.combined_stride = ds; }
        v.gates = static_cast<const float*>(bg.p); v.gates_stride = gs;
        v.normalized = static_cast<float*>(bn.p); v.normalized_stride = ns;
        v.norm = static_cast<const float*>(bw.p);
        v.rows = rows;
        if (down_i8) {
            v.down_codes = static_cast<std::int8_t*>(codes.p);
            v.down_deltas = static_cast<float*>(deltas.p);
        }
        if (reference) {
            // The production prefill kernels in launch order: combine, inject, HC norm.
            const void* hidden_in = bd.p;
            if (combine) {
                strix::testing::enqueue_elementwise_prefill_rows_test(true, bd.p, ds, br.p, ds, nullptr, 0U, v.combined, ds, rows, hidden_size, streams, stream);
                hidden_in = v.combined;
            }
            strix::testing::enqueue_elementwise_prefill_rows_test(false, bh.p, hs, hidden_in, ds, static_cast<const float*>(bg.p), gs, v.streams, hs, rows,
                hidden_size, streams, stream);
        }
        strix::testing::enqueue_qpf2k_inject_norm_test(geometry, v, reference, stream);
        check(hipStreamSynchronize(stream), "inject norm");
        auto out = bh.download();
        for (const auto& b : {bs.download(), bd.download(), bc.download(), bn.download()}) out.insert(out.end(), b.begin(), b.end());
        if (down_i8)
            for (const auto& b : {codes.download(), deltas.download()}) out.insert(out.end(), b.begin(), b.end());
        return out;
    };
    const auto expected = run(true), actual = run(false);
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (expected[i] != actual[i]) { if (!differ) first = i; ++differ; }
    std::cout << "inject norm rows " << rows << (combine ? " combine" : "") << (in_place ? " in place" : "") << " flavor " << flavor << ": "
              << expected.size() << " bytes" << (down_i8 ? " including INT8 operands" : "") << ", differ " << differ << '\n';
    if (differ) throw std::runtime_error("qpf2k inject norm differs from the window kernel at byte " + std::to_string(first));
}

// PF-2 fused routed merge (strix/moe_routed_merge.hpp): qpf2k_launch_inject_merge_norm against the incumbent pair,
// the K-quant prompt merge (a test-local copy of its arithmetic: fmaf over k ascending from 0, its BF16 rule, its
// zeroing / status rules) writing the routed row, then the combine inject norm. Every written byte (streams,
// combined, normalized, INT8 down operands) and the reported status must match.
// form 0: FP32 slots; 1: FP32 slots, H32 experts (zeroing); 2: BF16 route slots (zeroing); 3: BF16 route slots on
// an H32 checkpoint (zeroing; the standalone dispatch runs merge<true, uint16_t>).
void compare_inject_merge_norm(std::uint32_t rows, unsigned form, bool in_place, unsigned flavor, std::uint32_t top_k,
    hipStream_t stream, const strix::HipHyperMixLauncherConfig& geometry, bool down_i8 = false) {
    const auto hidden_size = geometry.hidden_size, streams = geometry.hc_count;
    const auto width = hidden_size * streams;
    const bool bf16_slots = form >= 2U, h32 = form == 1U || form == 3U, zeroing = strix::moe_merge::zeroing_form(h32, bf16_slots);
    std::mt19937 rng(4242U + rows * 3U + form * 7U + flavor * 11U + top_k);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto bf16 = [](float v) {
        return static_cast<std::uint16_t>(strix::moe_merge::merge_bf16_bits(std::bit_cast<std::uint32_t>(v)));
    };
    const std::uint64_t hs = (width + 64U) * 2ULL, ds = (hidden_size + 32U) * 2ULL, gs = 32U,
        ns = (width + geometry.lowrank + 64U) * 4ULL, ws = (top_k + 3U) * 4ULL;
    std::vector<std::uint16_t> hyper(rows * hs / 2U), hidden(rows * ds / 2U);
    for (auto& x : hyper) x = bf16(normal(rng));
    for (auto& x : hidden) x = bf16(normal(rng));
    // Route slots [row][k][hidden] and weights (padded row stride); flavor 1 plants non-finite slot values, flavor 2
    // large values whose chain sums cancel, flavor 3 envelope errors on some rows.
    const std::size_t slots = static_cast<std::size_t>(rows) * top_k * hidden_size;
    std::vector<float> raw32(slots), weights(rows * ws / 4U, 0.0F);
    std::vector<std::uint16_t> raw16(bf16_slots ? slots : 0U);
    for (std::size_t i = 0; i < slots; ++i) {
        float v = normal(rng);
        if (flavor == 2U && i % 97U < 2U) v *= 3.0e4F;
        if (flavor == 1U && i % 5003U == 17U) v = std::bit_cast<float>(i % 2U ? 0x7f800000U : 0x7fc00011U);
        if (bf16_slots) { raw16[i] = bf16(v); raw32[i] = std::bit_cast<float>(std::uint32_t{raw16[i]} << 16U); }
        else raw32[i] = v;
    }
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t k = 0; k < top_k; ++k) weights[r * ws / 4U + k] = std::abs(normal(rng)) / static_cast<float>(top_k);
    std::vector<unsigned> status(static_cast<std::size_t>(rows) * strix::moe_merge::status_words_per_row, 0U);
    if (flavor == 3U) for (std::uint32_t r = 1; r < rows; r += 7U) status[strix::moe_merge::status_words_per_row * r] = 2U << (r % 3U);
    const unsigned csr = 0U;
    // The standalone merge, element by element.
    std::vector<std::uint16_t> routed(rows * ds / 2U, 0U);
    unsigned expected_or = 0U;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const unsigned error = status[strix::moe_merge::status_words_per_row * r] | (zeroing ? csr : 0U);
        expected_or |= error;
        for (std::uint32_t p = 0; 2U * p < hidden_size; ++p) {
            float a = 0.0F, b = 0.0F;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const float w = weights[r * ws / 4U + k];
                const std::size_t at = (static_cast<std::size_t>(r) * top_k + k) * hidden_size + 2U * p;
                a = std::fma(w, raw32[at], a);
                b = std::fma(w, raw32[at + 1U], b);
            }
            const auto rule = [](float x) {
                const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
                if ((u & 0x7f800000U) == 0x7f800000U) return (u >> 16U) | ((u & 0xffffU) ? 0x40U : 0U);
                return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
            };
            std::uint32_t word = rule(a) | (rule(b) << 16U);
            if (zeroing && error) word = 0U;
            else if (zeroing && (!std::isfinite(a) || !std::isfinite(b))) { word = 0U; expected_or |= strix::moe_merge::projection_nonfinite; }
            routed[r * ds / 2U + 2U * p] = static_cast<std::uint16_t>(word);
            routed[r * ds / 2U + 2U * p + 1U] = static_cast<std::uint16_t>(word >> 16U);
        }
    }
    std::vector<float> gates(rows * gs / 4U), norm(width);
    for (auto& g : gates) g = 2.0F / (1.0F + std::exp(-normal(rng)));
    for (auto& w : norm) w = 1.0F + 0.1F * normal(rng);
    Buffer bh(hyper.size() * 2U), bs(hyper.size() * 2U), bd(hidden.size() * 2U), br(routed.size() * 2U), bg(gates.size() * 4U),
        bc(hidden.size() * 2U), bn(static_cast<std::size_t>(rows) * ns), bw(norm.size() * 4U),
        braw(bf16_slots ? raw16.size() * 2U : raw32.size() * 4U), bwt(weights.size() * 4U), bst(status.size() * 4U),
        bcsr(4U), bor(4U);
    const auto code_bytes = static_cast<std::size_t>(rows) * width;
    Buffer codes(down_i8 ? code_bytes : 1U), deltas(down_i8 ? code_bytes / 32U * sizeof(float) : 1U);
    bg.upload(gates); bw.upload(norm); br.upload(routed); bwt.upload(weights); bst.upload(status);
    bcsr.upload(std::vector<unsigned>{csr});
    if (bf16_slots) braw.upload(raw16); else braw.upload(raw32);
    const auto run = [&](bool fused) {
        bh.upload(hyper);
        bd.upload(hidden);
        for (Buffer* b : {&bs, &bc, &bn}) check(hipMemset(b->p, 0xa5, b->n), "poison");
        check(hipMemset(bor.p, 0, 4U), "clear status");
        if (down_i8) {
            check(hipMemset(codes.p, fused ? 0x5a : 0xa5, codes.n), "poison HC codes");
            check(hipMemset(deltas.p, fused ? 0x5a : 0xa5, deltas.n), "poison HC scales");
        }
        check(hipDeviceSynchronize(), "poison drain");
        strix::testing::Qpf2kInjectNormTestViews v;
        v.hyper = bh.p; v.hyper_stride = hs;
        v.streams = in_place ? bh.p : bs.p; v.streams_stride = hs;
        v.hidden = bd.p; v.hidden_stride = ds;
        v.combined = in_place ? bd.p : bc.p; v.combined_stride = ds;
        if (fused) {
            v.rawdots = braw.p; v.rawdots_bf16 = bf16_slots; v.merge_h32 = h32;
            v.route_weights = static_cast<const float*>(bwt.p); v.route_weights_stride = ws;
            v.merge_status = static_cast<const unsigned*>(bst.p);
            v.merge_csr_status = zeroing ? static_cast<const unsigned*>(bcsr.p) : nullptr;
            v.merge_status_or = static_cast<unsigned*>(bor.p);
            v.top_k = top_k;
        } else { v.routed = br.p; v.routed_stride = ds; }
        v.gates = static_cast<const float*>(bg.p); v.gates_stride = gs;
        v.normalized = static_cast<float*>(bn.p); v.normalized_stride = ns;
        v.norm = static_cast<const float*>(bw.p);
        v.rows = rows;
        if (down_i8) { v.down_codes = static_cast<std::int8_t*>(codes.p); v.down_deltas = static_cast<float*>(deltas.p); }
        strix::testing::enqueue_qpf2k_inject_norm_test(geometry, v, false, stream);
        check(hipStreamSynchronize(stream), "inject merge norm");
        auto out = bh.download();
        for (const auto& b : {bs.download(), bd.download(), bc.download(), bn.download()}) out.insert(out.end(), b.begin(), b.end());
        if (down_i8) for (const auto& b : {codes.download(), deltas.download()}) out.insert(out.end(), b.begin(), b.end());
        return out;
    };
    const auto expected = run(false), actual = run(true);
    unsigned reported = 0U;
    check(hipMemcpy(&reported, bor.p, 4U, hipMemcpyDeviceToHost), "status");
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (expected[i] != actual[i]) { if (!differ) first = i; ++differ; }
    std::cout << "inject merge norm rows " << rows << " form " << form << " top_k " << top_k << (in_place ? " in place" : "")
              << " flavor " << flavor << (down_i8 ? " int8" : "") << ": " << expected.size() << " bytes, differ " << differ
              << ", status " << reported << "/" << expected_or << '\n';
    if (differ) throw std::runtime_error("fused routed merge differs from merge + inject norm at byte " + std::to_string(first));
    if (reported != expected_or) throw std::runtime_error("fused routed merge reported a different status");
}

constexpr unsigned kOutput3Bands[] = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 12U, 16U, 24U, 32U, 48U, 64U};

void compare_v3_bands(std::uint32_t rows, bool bf16, unsigned flavor, hipStream_t stream) {
    Fixture f(rows, bf16, flavor, 1234U + rows + flavor * 17U + (bf16 ? 1U : 0U));
    const auto c = config(bf16);
    auto v = f.views();
    v.output3_band = 0U;
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(c, v, 1U, 7U, stream);
    check(hipStreamSynchronize(stream), "band reference");
    const auto expected = f.written();
    for (const unsigned band : kOutput3Bands) {
        f.reset(0xa5);
        // Different poison on valid output bytes prevents a missing store from inheriting the reference; guards stay equal.
        check(hipMemset2DAsync(f.output.p, f.output_stride, 0x5a, kHidden * (bf16 ? 2U : 4U), rows, stream), "band poison output");
        v.output3_band = band;
        strix::testing::enqueue_wide_hyper_rows_test(c, v, 1U, 7U, stream);
        check(hipStreamSynchronize(stream), "band candidate");
        const auto actual = f.written();
        if (expected.size() != actual.size()) throw std::runtime_error("v3 band written extent differs from band 0");
        std::size_t differ = 0, first = 0;
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (expected[i] != actual[i]) { if (!differ) first = i; ++differ; }
        std::cout << "v3 band " << band << " vs 0 rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << ": "
                  << expected.size() << " bytes, differ " << differ << '\n';
        if (differ) throw std::runtime_error("v3 band differs from band 0 at byte " + std::to_string(first));
    }
}

// STRIX_QPF2K_HC_LOWBAND (projection 4 -> output 7 band 16, the engine's route) against mode 0 on the same inputs:
//  - every valid destination byte (low values in the normalized rows, injection, output) is equal, while every destination is
//    poisoned differently in the two arms (0xa5 / 0x5a), so a missing store cannot inherit the reference; padding bytes keep
//    their own arm's poison (no stray store);
//  - bit 0 (more than 512 padded rows): each low value sits at its banded index with the bits mode 0 stored at k * pitch + r
//    (pitch = rows padded to 32), every other table slot still holds the poison; else the old layout, same check;
//  - low16: equal to mode 0's for rows < count without bit 1, untouched (poison) with bit 1;
//  - mode 0 again afterwards reproduces the reference (transition from a banded table), and an output-only seam call after a
//    banded / low16-skipping projection is refused (the shared scratch holds another layout).
void compare_lowband(std::uint32_t rows, bool bf16, unsigned flavor, hipStream_t stream) {
    Fixture f(rows, bf16, flavor, 4321U + rows + flavor * 19U + (bf16 ? 1U : 0U));
    const auto c = config(bf16);
    auto v = f.views();
    v.output3_band = 16U;
    // Pools hold whole 512-row blocks; a banded table of rows > 8192 (8224) reaches past 8192 rows.
    const std::size_t table_rows = std::max<std::size_t>(8192U, (std::size_t{rows} + 511U) / 512U * 512U);
    const std::size_t kTable = std::size_t{kRank} * table_rows, kLow16 = std::size_t{kRank} * table_rows;
    auto* table = const_cast<float*>(strix::testing::wide_hyper_rows_test_low_t());
    auto* low16 = const_cast<void*>(strix::testing::wide_hyper_rows_test_low16());
    const std::uint64_t out_bytes = kHidden * (bf16 ? 2U : 4U);
    struct Result { std::vector<unsigned char> written; std::vector<std::uint32_t> table; std::vector<std::uint16_t> low16; };
    const auto run = [&](unsigned mode, unsigned char poison) {
        f.reset(poison);
        check(hipMemsetAsync(table, poison, kTable * 4U, stream), "lowband poison table");
        check(hipMemsetAsync(low16, poison, kLow16 * 2U, stream), "lowband poison low16");
        v.low_band = mode;
        strix::testing::enqueue_wide_hyper_rows_test(c, v, 4U, 7U, stream);
        check(hipStreamSynchronize(stream), "lowband run");
        Result r{f.written(), std::vector<std::uint32_t>(kTable), std::vector<std::uint16_t>(kLow16)};
        check(hipMemcpy(r.table.data(), table, kTable * 4U, hipMemcpyDeviceToHost), "lowband table");
        check(hipMemcpy(r.low16.data(), low16, kLow16 * 2U, hipMemcpyDeviceToHost), "lowband low16");
        return r;
    };
    // Byte i of written(): normalized rows, then injection rows, then output rows. Valid = written by the step for row < rows.
    const std::size_t n_norm = f.normalized.n, n_inj = f.injection.n;
    const auto valid = [&](std::size_t i) {
        if (i < n_norm) { const auto o = i % kNormalizedStride; return o < (kWidth + kRank) * 4U; }  // input (restored) + low values
        i -= n_norm;
        if (i < n_inj) return i % kInjectionStride < kStreams * 4U;
        i -= n_inj;
        return i % f.output_stride < out_bytes;
    };
    const Result ref = run(0U, 0xa5);
    const std::uint32_t pitch = (rows + 31U) / 32U * 32U;
    const std::uint32_t p5a = 0x5a5a5a5aU;
    const std::uint16_t h5a = 0x5a5aU;
    for (const unsigned mode : {1U, 2U, 3U, 0U}) {
        const Result got = run(mode, 0x5a);
        std::size_t differ = 0, first = 0, stray = 0;
        for (std::size_t i = 0; i < ref.written.size(); ++i) {
            if (valid(i)) { if (ref.written[i] != got.written[i]) { if (!differ) first = i; ++differ; } }
            else stray += got.written[i] != 0x5aU;
        }
        const bool banded = (mode & 1U) && pitch > 512U;
        std::vector<char> hit(kTable, 0);
        std::size_t low_differ = 0, untouched_differ = 0, low16_differ = 0;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t k = 0; k < kRank; ++k) {
                const std::size_t at = banded ? std::size_t{r / 512U} * kRank * 512U + std::size_t{k} * 512U + r % 512U : std::size_t{k} * pitch + r;
                hit[at] = 1;
                low_differ += got.table[at] != ref.table[std::size_t{k} * pitch + r];
                const std::size_t h = std::size_t{r} * kRank + k;
                low16_differ += (mode & 2U) ? got.low16[h] != h5a : got.low16[h] != ref.low16[h];
            }
        for (std::size_t i = 0; i < kTable; ++i) untouched_differ += !hit[i] && got.table[i] != p5a;
        for (std::size_t h = std::size_t{rows} * kRank; h < kLow16; ++h) untouched_differ += got.low16[h] != h5a;
        std::cout << "lowband " << mode << " vs 0 rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << ": "
                  << ref.written.size() << " bytes, differ " << differ << ", stray " << stray << "; low table " << (banded ? "banded" : "old")
                  << ", differ " << low_differ << "; low16 " << ((mode & 2U) ? "skipped" : "written") << ", differ " << low16_differ
                  << "; untouched differ " << untouched_differ << '\n';
        if (differ) throw std::runtime_error("lowband differs from mode 0 at byte " + std::to_string(first));
        if (stray || untouched_differ) throw std::runtime_error("lowband stored outside the destinations of mode 0");
        if (low_differ) throw std::runtime_error("lowband low table is not a relocation of mode 0's");
        if (low16_differ) throw std::runtime_error("lowband low16 differs from its expectation");
    }
    // Refusal of output-only seams after a banded (bit 0) or low16-skipping (bit 1) projection; accepted after mode 0.
    for (const unsigned mode : {1U, 2U}) {
        if (mode == 1U && pitch <= 512U) continue;
        static_cast<void>(run(mode, 0x5a));
        bool refused = false;
        auto w = f.views();
        w.output3_band = mode == 1U ? 16U : UINT32_MAX;
        try { strix::testing::enqueue_wide_hyper_rows_test(c, w, 255U, mode == 1U ? 7U : 2U, stream); }
        catch (const std::invalid_argument&) { refused = true; }
        check(hipStreamSynchronize(stream), "lowband seam");
        if (!refused) throw std::runtime_error("lowband: an output-only seam read low values of another layout");
    }
    static_cast<void>(run(0U, 0x5a));
    {
        auto w = f.views();
        w.output3_band = 16U;
        strix::testing::enqueue_wide_hyper_rows_test(c, w, 255U, 7U, stream);
        check(hipStreamSynchronize(stream), "lowband seam after mode 0");
    }
}

void bench(hipStream_t stream) {
    // STRIX_HC_WIDE_BENCH_ROWS: bench row count (default 2048; the engine's tiled prefill blocks are 8192 rows).
    const std::uint32_t n = [] { const char* v = ::strix::levers::raw("STRIX_HC_WIDE_BENCH_ROWS"); return v ? static_cast<std::uint32_t>(std::atoi(v)) : 2048U; }();
    Fixture f(n, true, 0U, 99U);
    const auto c = config(true);
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event"); check(hipEventCreate(&b), "event");
    // FP16 rows for the FP16-input projection (zeros: timing only).
    Buffer half(static_cast<std::size_t>(n) * (kWidth + 64U) * 2U);
    check(hipMemset(half.p, 0, half.n), "half rows");
    check(hipDeviceSynchronize(), "init drain");
    const void* rows16 = nullptr;
    const auto time = [&](unsigned projection, unsigned output, unsigned band = UINT32_MAX, bool zero_low_rank_stride = false,
                          unsigned low_band = UINT32_MAX) {
        std::vector<float> samples;
        auto v = f.views();
        v.normalized16 = rows16;
        v.normalized16_pitch = kWidth + 64U;
        v.output3_band = band;
        v.output3_zero_low_rank_stride = zero_low_rank_stride;
        v.low_band = low_band;
        for (unsigned it = 0; it < 25U; ++it) {
            check(hipEventRecord(a, stream), "record");
            strix::testing::enqueue_wide_hyper_rows_test(c, v, projection, output, stream);
            check(hipEventRecord(b, stream), "record");
            check(hipEventSynchronize(b), "sync");
            float ms = 0; check(hipEventElapsedTime(&ms, a, b), "elapsed");
            if (it >= 5U) samples.push_back(ms * 1000.0F);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2U];
    };
    const double flop = 2.0 * n * 10240.0 * 324.0, flop_out = 2.0 * n * 10240.0 * 320.0;
    // STRIX_HC_WIDE_BENCH_LOWBAND=1: the engine's HC transaction (pack + qpf2k projection 4 -> output v3 band 16) with
    // STRIX_QPF2K_HC_LOWBAND mode 0 vs modes 1 / 3: A/A, then three A B B A rounds per mode (median of 20 launches each).
    if (::strix::levers::raw("STRIX_HC_WIDE_BENCH_LOWBAND")) {
        const auto arm = [&](unsigned mode) { return time(4U, 7U, 16U, false, mode); };
        static_cast<void>(arm(0U));
        const float aa0 = arm(0U), aa1 = arm(0U);
        std::cout << "bench lowband rows " << n << " A/A mode 0: " << aa0 << " " << aa1 << " us\n";
        for (const unsigned mode : {1U, 3U, 2U})
            for (unsigned round = 0; round < 3U; ++round) {
                const float a0 = arm(0U), b0 = arm(mode), b1 = arm(mode), a1 = arm(0U);
                std::cout << "bench lowband rows " << n << " mode " << mode << " round " << round << ": A " << a0 << " B " << b0 << " B " << b1
                          << " A " << a1 << " us | B/A " << (b0 + b1) / (a0 + a1) << '\n';
            }
        return;
    }
    {
        // STRIX_QPF2K_HC output v3 (seam kernels 7..10) against the lane-chain output 1 it replaces: A B A B A B A
        // (A = output 1, B = form 7, the engine's form), then the attribution forms 8 (no low prefetch),
        // 9 (base epilogue), 10 (prefetch two blocks ahead), 11 (32-step loop), each followed by output 1. Medians of 20 launches.
        strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, 1U, stream);
        // Band 0 / B / 0 / B, each median after its own warmup; all arms use the same lows and up weights.
        for (const unsigned band : kOutput3Bands)
            for (unsigned i = 0; i < 4U; ++i) {
                const unsigned bnd = i % 2U ? band : 0U;
                const float us = time(255U, 7U, bnd);
                std::cout << "bench v3 band " << bnd << " rows " << n << ": " << us << " us\n";
            }
        const float diagnostic = time(255U, 7U, 0U, true);
        std::cout << "bench v3 band 0 rows " << n << " low-rank stride 0 diagnostic (outputs discarded): " << diagnostic << " us\n";
        if (::strix::levers::raw("STRIX_HC_WIDE_BENCH_V3_BAND_ONLY")) return;
        for (unsigned i = 0; i < 7U; ++i) {
            const unsigned form = i % 2U ? 7U : 1U;
            const float us = time(255U, form);
            std::cout << "bench v3 rows " << n << " aba " << i << " output " << form << ": " << us << " us (" << flop_out / us / 1e6 << " TFLOPS)\n";
        }
        for (const unsigned form : {8U, 9U, 10U, 11U, 12U, 13U}) {
            const float us = time(255U, form), a2 = time(255U, 1U);
            std::cout << "bench v3 rows " << n << " output " << form << ": " << us << " us (" << flop_out / us / 1e6 << " TFLOPS) | output 1 after: " << a2 << " us\n";
        }
        if (::strix::levers::raw("STRIX_HC_WIDE_BENCH_V3_ONLY")) return;
    }
    for (unsigned projection = 0; projection <= 1U; ++projection) {
        const float us = time(projection, 255U);
        std::cout << "bench rows " << n << " projection " << projection << ": " << us << " us (" << flop / us / 1e6 << " TFLOPS)\n";
    }
    {
        const float us = time(2U, 1U);
        std::cout << "bench rows " << n << " projection 2 + output 1 (WMMA + lane chain, with pack): " << us << " us\n";
    }
    {
        const float us = time(2U, 255U), qus = time(3U, 255U), q4 = time(4U, 255U);
        std::cout << "bench rows " << n << " projection 2 (WMMA, with pack): " << us << " us (" << flop / us / 1e6 << " TFLOPS) | qpf2k projection 3: "
                  << qus << " us (" << flop / qus / 1e6 << " TFLOPS) | qpf2k projection 4 (v2): " << q4 << " us (" << flop / q4 / 1e6 << " TFLOPS)\n";
        rows16 = half.p;
        const float hus = time(2U, 255U);
        rows16 = nullptr;
        std::cout << "bench rows " << n << " projection 2, FP16 rows (with pack): " << hus << " us (" << flop / hus / 1e6 << " TFLOPS)\n";
    }
    {
        strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, 1U, stream);
        const float us = time(255U, 1U), qus = time(255U, 3U);
        std::cout << "bench rows " << n << " output 1: " << us << " us (" << flop_out / us / 1e6 << " TFLOPS) | qpf2k output 3 (with pack): "
                  << qus << " us (" << flop_out / qus / 1e6 << " TFLOPS)\n";
        for (const unsigned form : {4U, 5U, 6U}) {
            const float fus = time(255U, form);
            std::cout << "bench rows " << n << " qpf2k output " << form << (form == 4U ? " (v2 blocks of 8)" : form == 5U ? " (blocks of 4)" : " (blocks of 10)")
                      << " (with pack): " << fus << " us (" << flop_out / fus / 1e6 << " TFLOPS)\n";
        }
        const float us2 = time(255U, 1U);
        std::cout << "bench rows " << n << " output 1 (again): " << us2 << " us\n";
    }
    if (::strix::levers::raw("STRIX_HC_WIDE_BENCH_INJECT")) {
        // Folded inject (+ combine) + norm kernel at n rows, in place (timing only).
        hipEvent_t a2, b2;
        check(hipEventCreate(&a2), "event");
        check(hipEventCreate(&b2), "event");
        Buffer h(static_cast<std::size_t>(n) * (kWidth + 64U) * 2U), d(static_cast<std::size_t>(n) * (kHidden + 32U) * 2U),
            r(static_cast<std::size_t>(n) * (kHidden + 32U) * 2U), g(static_cast<std::size_t>(n) * 32U), nn(static_cast<std::size_t>(n) * kNormalizedStride),
            w(kWidth * 4U);
        check(hipMemset(h.p, 0x3c, h.n), "init"); check(hipMemset(d.p, 0x3c, d.n), "init"); check(hipMemset(r.p, 0x3c, r.n), "init");
        check(hipMemset(g.p, 0, g.n), "init"); check(hipMemset(w.p, 0, w.n), "init");
        check(hipDeviceSynchronize(), "init drain");
        for (const bool combine : {false, true}) {
            strix::testing::Qpf2kInjectNormTestViews v;
            v.hyper = h.p; v.hyper_stride = (kWidth + 64U) * 2U; v.streams = h.p; v.streams_stride = v.hyper_stride;
            v.hidden = d.p; v.hidden_stride = (kHidden + 32U) * 2U;
            if (combine) { v.routed = r.p; v.routed_stride = v.hidden_stride; v.combined = d.p; v.combined_stride = v.hidden_stride; }
            v.gates = static_cast<const float*>(g.p); v.gates_stride = 32U;
            v.normalized = static_cast<float*>(nn.p); v.normalized_stride = kNormalizedStride;
            v.norm = static_cast<const float*>(w.p);
            v.rows = n;
            std::vector<float> samples;
            for (unsigned it = 0; it < 25U; ++it) {
                check(hipEventRecord(a2, stream), "record");
                strix::testing::enqueue_qpf2k_inject_norm_test(c, v, false, stream);
                check(hipEventRecord(b2, stream), "record");
                check(hipEventSynchronize(b2), "sync");
                float ms = 0;
                check(hipEventElapsedTime(&ms, a2, b2), "elapsed");
                if (it >= 5U) samples.push_back(ms * 1000.0F);
            }
            std::sort(samples.begin(), samples.end());
            const double bytes = static_cast<double>(n) * (kWidth * 2.0 * 2.0 + kWidth * 4.0 + kHidden * 2.0 * (combine ? 3.0 : 1.0));
            const double us = samples[samples.size() / 2U];
            // The same work as today's separate production launches: [combine], inject, HC norm.
            std::vector<float> base;
            for (unsigned it = 0; it < 25U; ++it) {
                check(hipEventRecord(a2, stream), "record");
                if (combine) strix::testing::enqueue_elementwise_prefill_rows_test(true, d.p, v.hidden_stride, r.p, v.hidden_stride, nullptr, 0U, d.p,
                    v.hidden_stride, n, kHidden, kStreams, stream);
                strix::testing::enqueue_elementwise_prefill_rows_test(false, h.p, v.hyper_stride, d.p, v.hidden_stride, static_cast<const float*>(g.p), 32U,
                    h.p, v.hyper_stride, n, kHidden, kStreams, stream);
                strix::testing::enqueue_qpf2k_inject_norm_test(c, v, true, stream);
                check(hipEventRecord(b2, stream), "record");
                check(hipEventSynchronize(b2), "sync");
                float ms = 0;
                check(hipEventElapsedTime(&ms, a2, b2), "elapsed");
                if (it >= 5U) base.push_back(ms * 1000.0F);
            }
            std::sort(base.begin(), base.end());
            std::cout << "bench rows " << n << " qpf2k inject+norm" << (combine ? "+combine" : "") << ": " << us << " us ("
                      << bytes / us / 1e3 << " GB/s of " << bytes / 1e6 << " MB) | separate production launches " << base[base.size() / 2U] << " us\n";
        }
    }
    for (unsigned output = 0; output <= 2U; ++output) {
        // The wide2 output kernel reads the transposed low values the wide2 projection writes, the WMMA output kernel
        // the FP16 low values of the WMMA projection.
        strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), output == 2U ? 2U : 1U, 1U, stream);
        const float us = time(255U, output);
        std::cout << "bench rows " << n << " output " << output << ": " << us << " us (" << flop_out / us / 1e6 << " TFLOPS)\n";
    }
}
// Isolated output arithmetic: finite unsaturated dots and a separate special-value
// case. Synthetic normalized rows / Q8 weights are representative distributions,
// not a model capture or a model-quality qualification.
void fixtures_out16(hipStream_t stream) {
    for (const bool bf16 : {true, false}) {
        for (unsigned flavor = 0; flavor < 5U; ++flavor)
            compare(8192U, bf16, flavor, 4U, 14U, stream, 2U, 2U);
        for (const std::uint32_t rows : {8U, 33U, 513U, 8191U, 8192U}) {
            // Check omitted/poisoned tails and every guard byte, including partial tiles.
            compare(rows, bf16, 0U, 4U, 14U, stream, 2U, 2U);
            Fixture f(rows, bf16, 0U, 808U);
            const auto c = config(bf16);
            f.reset(0xa5);
            strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 4U, 255U, stream);
            check(hipStreamSynchronize(stream), "out16 low allocation");
            std::mt19937 rng(901U);
            std::normal_distribution<float> normal(0.0F, 0.08F);
            std::vector<_Float16> lows(static_cast<std::size_t>(rows) * kRank);
            for (auto& v : lows) v = static_cast<_Float16>(normal(rng));
            auto up = q8_weights(kStreams * kHidden, kRank, 0U, rng);
            // Small finite Q8 scales keep gates away from saturation.
            for (std::size_t b = 0; b < up.size() / 34U; ++b) { up[34U * b] = 0U; up[34U * b + 1U] = 0x18U; }
            for (unsigned special = 0; special < 3U; ++special) {
                if (special == 1U) {
                    // Half subnormal, signed zero, infinity and NaN payloads in lows;
                    // FP32 specials in the normalized mix, including finite-dot rows.
                    constexpr std::array<std::uint16_t, 8> h{0U, 0x8000U, 1U, 0x8001U, 0x7c00U, 0xfc00U, 0x7e01U, 0xfe55U};
                    constexpr std::array<std::uint32_t, 8> x{0U, 0x80000000U, 1U, 0x80000001U, 0x7f800000U, 0xff800000U, 0x7fc00001U, 0xffc00123U};
                    for (unsigned i = 0; i < h.size(); ++i) {
                        std::memcpy(&lows[static_cast<std::size_t>(i) * kRank + i], &h[i], 2U);
                        for (unsigned s = 0; s < kStreams; ++s)
                            std::memcpy(f.normalized_host.data() + static_cast<std::size_t>((i + 1U) % rows) * kNormalizedStride +
                                (s * kHidden + i) * 4U, &x[i], 4U);
                    }
                } else if (special == 2U) {
                    // Decode special Q8 scales through the actual HCW2 pack expression.
                    constexpr std::array<std::uint16_t, 8> h{0U, 0x8000U, 1U, 0x8001U, 0x7c00U, 0xfc00U, 0x7e01U, 0xfe55U};
                    for (unsigned i = 0; i < h.size(); ++i) {
                        const std::size_t b = static_cast<std::size_t>(i * 163U) * 34U;
                        up[b] = static_cast<std::uint8_t>(h[i] & 255U);
                        up[b + 1U] = static_cast<std::uint8_t>(h[i] >> 8U);
                    }
                }
                f.up.upload(up);
                check(hipMemcpy(const_cast<void*>(strix::testing::wide_hyper_rows_test_low16()), lows.data(), lows.size() * 2U,
                    hipMemcpyHostToDevice), "out16 synthetic lows");
                f.reset(0xa5);
                strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 255U, 2U, stream);
                check(hipStreamSynchronize(stream), "out16 reference");
                const auto expected = f.output.download();
                f.reset(0x5a);
                strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 255U, 14U, stream);
                check(hipStreamSynchronize(stream), "out16 candidate");
                const auto actual = f.output.download();
                // Compare every active byte exactly (including NaN payloads and -0);
                // padding must retain the distinct poison in each arm.
                const std::size_t active = kHidden * (bf16 ? 2U : 4U);
                for (unsigned r = 0; r < rows; ++r)
                    for (std::size_t b = 0; b < f.output_stride; ++b) {
                        const std::size_t i = static_cast<std::size_t>(r) * f.output_stride + b;
                        if (b < active ? expected[i] != actual[i] : (expected[i] != 0xa5U || actual[i] != 0x5aU))
                            throw std::runtime_error("out16 != HCW2 at byte " + std::to_string(i));
                    }
                std::cout << "out16 == HCW2 rows " << rows << " bf16 " << bf16 << " specials " << special << '\n';
            }
        }
    }
    // Run separately with HC=1 / LOWBAND=3 (hc_output_wmma on by default): exercise the production
    // selector (2/1), proving it retains low16 despite the default lowband mode.
    if (strix::prefill_option_enabled(strix::PrefillOption::hc_output_wmma)) {
        Fixture f(8192U, true, 4U, 611U);
        auto c = config(true);
        c.fast_prefill_wmma = true;
        f.reset(0xa5);
        strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, 2U, stream);
        check(hipStreamSynchronize(stream), "out16 automatic reference");
        auto expected = f.written();
        // OUT16 reads the FP16 lows. Its unused FP32 tail retains the reset
        // bytes when the prefetch projection omits those stores.
        const bool poison_tail = strix::envcfg::flag("STRIX_QPF2K_HC_LOW32_POISON", false);
        const bool omit_tail = !strix::envcfg::flag("STRIX_QPF2K_HC_LOW32", false) &&
            !strix::envcfg::flag("STRIX_QPF2K_HC_CHECK", false);
        if (poison_tail || omit_tail)
            for (std::size_t row = 0; row < f.rows; ++row)
                std::memset(expected.data() + row * kNormalizedStride + kWidth * 4U, poison_tail ? 0xff : 0xa5,
                            kRank * 4U);
        f.reset(0xa5);
        strix::testing::enqueue_wide_hyper_rows_test(c, f.views(), 2U, 1U, stream);
        check(hipStreamSynchronize(stream), "out16 automatic candidate");
        if (expected != f.written()) throw std::runtime_error("automatic out16 route != HCW2");
        std::cout << "automatic out16 route == HCW2 rows 8192\n";
    }
}

void bench_out16(hipStream_t stream) {
    constexpr unsigned rows = 8192U;
    const unsigned n = [] {
        const char* v = ::strix::levers::raw("STRIX_HC_OUT16_BENCH_N");
        const int value = v ? std::atoi(v) : 31;
        if (value < 3 || value > 10000) throw std::invalid_argument("OUT16 bench N must be 3..10000");
        return static_cast<unsigned>(value);
    }();
    Fixture f(rows, true, 4U, 99U);  // nonsaturated model-like gates
    auto c = config(true);
    c.fast_prefill_wmma = true;  // output3 includes its production up-copy
    auto v = f.views();
    v.low_band = 0U;  // output-only arms share both complete low images
    v.output3_band = 16U;
    strix::testing::enqueue_wide_hyper_rows_test(c, v, 4U, 7U, stream);
    check(hipStreamSynchronize(stream), "bench lows");
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event"); check(hipEventCreate(&b), "event");
    // Both output-only speed gate and matched projection+output transaction.
    // Interleave arms each iteration, rotate order, discard five warmups per arm.
    for (const unsigned projection : {255U, 4U}) {
        std::array<std::vector<float>, 3> samples;
        constexpr std::array<unsigned, 3> forms{7U, 2U, 14U};
        for (unsigned it = 0; it < n + 5U; ++it)
            for (unsigned q = 0; q < 3U; ++q) {
                const unsigned arm = (q + it) % 3U;
                v.output3_band = arm == 0U ? 16U : UINT32_MAX;
                // Full transactions use today's default lowband=3 for output3;
                // WMMA arms must retain low16. Output-only uses common flat lows.
                v.low_band = projection == 4U && arm == 0U ? 3U : 0U;
                check(hipEventRecord(a, stream), "record");
                strix::testing::enqueue_wide_hyper_rows_test(c, v, projection, forms[arm], stream);
                check(hipEventRecord(b, stream), "record");
                check(hipEventSynchronize(b), "sync");
                float ms = 0;
                check(hipEventElapsedTime(&ms, a, b), "elapsed");
                if (it >= 5U) samples[arm].push_back(ms * 1000.0F);
            }
        std::array<float, 3> medians{};
        for (unsigned arm = 0; arm < 3U; ++arm) {
            auto& s = samples[arm];
            std::sort(s.begin(), s.end());
            medians[arm] = s.size() % 2U ? s[s.size() / 2U] : (s[s.size() / 2U - 1U] + s[s.size() / 2U]) * 0.5F;
            std::cout << "out16 bench rows " << rows << " projection " << projection << " output " << forms[arm]
                      << " lowband " << (projection == 4U && arm == 0U ? 3U : 0U)
                      << " median_us " << medians[arm] << " N " << n << '\n';
        }
        std::cout << "out16 speedup_vs_output3 " << medians[0] / medians[2] << " projection " << projection << '\n';
    }
    check(hipEventDestroy(a), "event destroy"); check(hipEventDestroy(b), "event destroy");
}

void fixtures_lowband(hipStream_t stream) {
    for (const std::uint32_t rows : {8U, 32U, 480U, 511U, 512U, 513U, 544U, 1000U, 1032U, 4097U, 8191U, 8192U, 8224U})
        for (const unsigned flavor : {0U, 3U}) compare_lowband(rows, true, flavor, stream);
    for (const std::uint32_t rows : {513U, 8192U})
        for (const unsigned flavor : {1U, 2U}) compare_lowband(rows, true, flavor, stream);
    for (const std::uint32_t rows : {40U, 1032U, 8192U}) compare_lowband(rows, false, 3U, stream);
    std::cout << "qpf2k HC low band == mode 0: ok\n";
}
void fixtures_v3(hipStream_t stream) {
    for (const bool bf16 : {true, false})
        for (const std::uint32_t rows : {8U, 32U, 1032U, 8192U})
            for (unsigned flavor = 0; flavor < 4U; ++flavor) compare_v3_bands(rows, bf16, flavor, stream);
    // STRIX_QPF2K_HC output v3 (seam kernel 7 = the engine's form; 8..11 = the bench's attribution forms) == the
    // lane-chain output 1 it replaces (same inputs, every written byte), every flavor incl. non-finite scales / values,
    // partial 32-row groups; form 7 also == the reference forms.
    for (const bool bf16 : {true, false})
        for (const std::uint32_t rows : {8U, 40U, 264U, 2048U})
            for (unsigned flavor = 0; flavor < 4U; ++flavor) compare(rows, bf16, flavor, 1U, 7U, stream, 1U, 1U);
    for (const bool bf16 : {true, false})
        for (unsigned flavor = 0; flavor < 3U; ++flavor) compare(264U, bf16, flavor, 1U, 7U, stream);
    compare(8192U, true, 2U, 1U, 7U, stream, 1U, 1U);
    compare(8192U, true, 3U, 1U, 7U, stream, 1U, 1U);
    compare(8192U, false, 0U, 1U, 7U, stream, 1U, 1U);
    for (const unsigned form : {8U, 9U, 10U, 11U, 12U, 13U}) {
        for (const std::uint32_t rows : {40U, 264U})
            for (const unsigned flavor : {1U, 3U}) compare(rows, true, flavor, 1U, form, stream, 1U, 1U);
        compare(8192U, true, 0U, 1U, form, stream, 1U, 1U);
    }
    std::cout << "qpf2k HC output v3 == lane-chain output: ok\n";
}
#include "hip_hc_recompute_norm_fixtures.inc"
#include "hip_hc_inverse_reuse_fixtures.inc"
// Prompt-only WMMA geometry (Qwen4 35B-A3B: hidden 2048, 4 streams, rank 256): the WMMA projection (kernel 2, and the
// prefetching form 4) with the WMMA outputs (kernel 2, out16 form 14) on that geometry's extents, against a host FP64
// reference of the HC step (Q8_0 effective weights scale * code): low = silu(n . down_k / 4), injection =
// 2 sigmoid(n . inject_s / 4), output_f = sum_s n_s,f sigmoid(low . up_s,f) / 4. Not bitwise (FP16 operands). Metric:
// norm-wise RMS relative error ||got - ref||_2 / ||ref||_2 per value family (the Flash-Next fast-form metric,
// compare_fast). Bounds: low values (FP32 tail and the FP16 low copy the outputs read) and injection under 2e-2;
// the output kernel against the FP64 output of its own operands (device FP16 lows, FP16 up pack, FP32 rows) under
// 4e-3 (two BF16 half-ulps RMS: storage rounding plus FP32 accumulation; an indexing, pitch, column-block or LDS
// defect is O(1)); the end-to-end output under max(2e-2, operand error + 4e-3), where the operand error is that FP64
// output of the device operands against the exact one. The gates sigmoid(low . up) are saturated with these weights
// (Q8_0 scales 2^-6 .. 2^-2) and the outlier channels of flavor 2 (300x) carry ~all of ||ref||
// on 16 features per row: one gate flipped by the FP16 operand rounding moves the output norm-wise by a few 1e-2 at
// 40 rows. That is the FP16-operand form's error (the Flash-Next fast form shows the same flips: per-value max 4-8x
// RMS), not the kernel's; `fp16-low` prints the host RNE of the exact lows through the same FP16 up pack. Forms 4
// and 2 of the projection write equal bytes (as on the fast-path geometry); the Q8_0 injection (expanded to FP32
// per call) equals the FP32 injection of the same effective weights bitwise.
// --time-out16: hipEvent per call at 8192 rows (first call, then median and minimum of 21 after 3 warmups) of the
// projection + out16 transaction (`projection`, output 14) and, where the geometry compiles a skipped projection
// (Flash-Next: the lows come from the full call), of the out16 output form alone. The prompt-only geometry admits only
// projection 2 + output 14: its out16 share comes from a kernel trace of this mode.
void time_out16(const char* geometry, strix::HipHyperMixLauncherConfig c, strix::testing::WideHyperRowsTestViews v,
    unsigned projection, bool output_only, hipStream_t stream) {
    c.fast_prefill_wmma = true;
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event"); check(hipEventCreate(&b), "event");
    const auto timed = [&](unsigned projection) {
        check(hipEventRecord(a, stream), "record");
        strix::testing::enqueue_wide_hyper_rows_test(c, v, projection, 14U, stream);
        check(hipEventRecord(b, stream), "record");
        check(hipEventSynchronize(b), "sync");
        float ms = 0;
        check(hipEventElapsedTime(&ms, a, b), "elapsed");
        return ms;
    };
    const float full_first = timed(projection), first = output_only ? timed(255U) : 0.0F;
    std::vector<float> out16, full;
    for (unsigned it = 0; it < 24U; ++it) {
        const float o = output_only ? timed(255U) : 0.0F, t = timed(projection);
        if (it >= 3U) { out16.push_back(o); full.push_back(t); }
    }
    std::sort(out16.begin(), out16.end());
    std::sort(full.begin(), full.end());
    std::cout << "time-out16 " << geometry << " rows " << v.rows;
    if (output_only)
        std::cout << " out16 first_ms " << first << " median_ms " << out16[out16.size() / 2U] << " min_ms " << out16.front() << " |";
    std::cout << " projection " << projection << " + out16 first_ms " << full_first << " median_ms " << full[full.size() / 2U]
              << " min_ms " << full.front() << '\n';
    check(hipEventDestroy(a), "event"); check(hipEventDestroy(b), "event");
}

namespace prompt_geometry {
constexpr std::uint32_t kHidden = 2048U, kStreams = 4U, kRank = 256U, kWidth = kHidden * kStreams;
constexpr std::uint64_t kNormalizedStride = (kWidth + kRank + 64U) * 4U, kInjectionStride = 64U;
float q8_value(const std::vector<std::uint8_t>& w, std::size_t block, unsigned k) {
    const std::uint16_t bits = static_cast<std::uint16_t>(w[block * 34U] | (w[block * 34U + 1U] << 8U));
    const _Float16 scale = std::bit_cast<_Float16>(bits);
    return static_cast<float>(scale) * static_cast<float>(static_cast<std::int8_t>(w[block * 34U + 2U + k]));
}
std::vector<float> dequant(const std::vector<std::uint8_t>& w, std::uint32_t rows, std::uint32_t cols) {
    std::vector<float> out(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = q8_value(w, i / 32U, static_cast<unsigned>(i % 32U));
    return out;
}
struct Fixture {
    std::uint32_t rows;
    bool bf16;
    std::uint64_t output_stride;
    Buffer normalized, injection, output, down, inject, inject_q8, up;
    std::vector<float> n, down_f, inject_f, up_f, up16_f;
    Fixture(std::uint32_t r, bool bf, unsigned flavor, std::uint32_t seed)
        : rows(r), bf16(bf), output_stride((kHidden + 32U) * (bf ? 2U : 4U)),
          normalized(static_cast<std::size_t>(r) * kNormalizedStride), injection(static_cast<std::size_t>(r) * kInjectionStride),
          output(static_cast<std::size_t>(r) * output_stride), down(static_cast<std::size_t>(kRank) * (kWidth / 32U) * 34U),
          inject(static_cast<std::size_t>(kStreams) * kWidth * 4U), inject_q8(static_cast<std::size_t>(kStreams) * (kWidth / 32U) * 34U),
          up(static_cast<std::size_t>(kStreams) * kHidden * (kRank / 32U) * 34U) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        n.assign(static_cast<std::size_t>(r) * kNormalizedStride / 4U, 0.0F);
        for (std::uint32_t row = 0; row < r; ++row)
            for (std::uint32_t i = 0; i < kWidth; ++i) {
                float v = normal(rng);
                if (flavor == 2U) v *= (i % 512U < 4U) ? 300.0F : 1.0F;  // outlier channels
                n[static_cast<std::size_t>(row) * kNormalizedStride / 4U + i] = v;
            }
        normalized.upload(n);
        const auto dw = q8_weights(kRank, kWidth, flavor, rng), uw = q8_weights(kStreams * kHidden, kRank, flavor, rng);
        down.upload(dw);
        up.upload(uw);
        down_f = dequant(dw, kRank, kWidth);
        up_f = dequant(uw, kStreams * kHidden, kRank);
        up16_f.resize(up_f.size());  // the FP16 up pack (hcw_pack_up_kernel): RNE of scale * code
        for (std::size_t i = 0; i < up_f.size(); ++i) up16_f[i] = static_cast<float>(static_cast<_Float16>(up_f[i]));
        // Small injection weights as Q8_0 (scale 2^-10 .. 2^-9): the FP32 tensor holds the same effective values.
        std::vector<std::uint8_t> iw(inject_q8.n);
        std::uniform_int_distribution<int> code(-128, 127), mant(0, 1023);
        for (std::size_t b = 0; b < iw.size() / 34U; ++b) {
            const auto scale = static_cast<std::uint16_t>((5U << 10U) | static_cast<unsigned>(mant(rng)));
            iw[b * 34U] = static_cast<std::uint8_t>(scale & 255U);
            iw[b * 34U + 1U] = static_cast<std::uint8_t>(scale >> 8U);
            for (unsigned k = 0; k < 32U; ++k) iw[b * 34U + 2U + k] = static_cast<std::uint8_t>(code(rng));
        }
        inject_q8.upload(iw);
        inject_f = dequant(iw, kStreams, kWidth);
        inject.upload(inject_f);
    }
    strix::testing::WideHyperRowsTestViews views(bool q8_injection) const {
        strix::testing::WideHyperRowsTestViews v;
        v.normalized = static_cast<float*>(normalized.p); v.normalized_stride = kNormalizedStride;
        v.injection = static_cast<float*>(injection.p); v.injection_stride = kInjectionStride;
        v.output = output.p; v.output_stride = output_stride;
        v.rows = rows; v.down = down.p; v.up = up.p;
        v.inject = q8_injection ? inject_q8.p : inject.p;
        v.inject_type = q8_injection ? 8U : 0U;
        return v;
    }
    void reset(unsigned char poison) {
        std::vector<float> x = n;
        std::vector<unsigned char> bytes(x.size() * 4U);
        std::memcpy(bytes.data(), x.data(), bytes.size());
        for (std::uint32_t row = 0; row < rows; ++row)
            std::memset(bytes.data() + row * kNormalizedStride + kWidth * 4U, poison, kNormalizedStride - kWidth * 4U);
        normalized.upload(bytes);
        check(hipMemset(injection.p, poison, injection.n), "poison injection");
        check(hipMemset(output.p, poison, output.n), "poison output");
        check(hipDeviceSynchronize(), "poison drain");
    }
    std::vector<unsigned char> written() const {
        auto a = normalized.download(), b = injection.download(), c = output.download();
        a.insert(a.end(), b.begin(), b.end());
        a.insert(a.end(), c.begin(), c.end());
        return a;
    }
};
strix::HipHyperMixLauncherConfig config(bool bf16) {
    strix::HipHyperMixLauncherConfig c;
    c.hidden_size = kHidden; c.hc_count = kStreams; c.lowrank = kRank; c.rms_epsilon = 1e-6F;
    c.parallel = true; c.fast_prefill_wmma = true;
    c.activation = bf16 ? strix::HipActivationStorage::bf16 : strix::HipActivationStorage::fp32;
    return c;
}
double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
// One HC step: projection `projection` (2 | 4) and output `output` (2 | 14) against the FP64 reference.
void compare_reference(std::uint32_t rows, bool bf16, unsigned flavor, unsigned projection, unsigned output, bool q8_injection,
    hipStream_t stream, bool q8_bf16 = false, bool f32_oracle = false) {
    Fixture f(rows, bf16, flavor, 777U + rows + flavor * 31U + (bf16 ? 1U : 0U));
    f.reset(0xa5);
    auto cfg = config(bf16);
    cfg.prefill_q8_bf16 = q8_bf16;
    strix::testing::enqueue_wide_hyper_rows_test(cfg, f.views(q8_injection), projection, output, stream);
    check(hipStreamSynchronize(stream), "prompt geometry candidate");
    const auto an = f.normalized.download(), ai = f.injection.download(), ao = f.output.download();
    // Out16 calls with the prefetching projection skip the FP32 low tail (LowMode 4): their low values are read from
    // the FP16 low copy, and the tail keeps its poison.
    const bool tail_skipped = projection == 4U && output == 14U && !strix::envcfg::flag("STRIX_QPF2K_HC_LOW32", false);
    std::vector<_Float16> low16(static_cast<std::size_t>(rows) * kRank);
    check(hipMemcpy(low16.data(), strix::testing::wide_hyper_rows_test_low16(), low16.size() * 2U, hipMemcpyDeviceToHost), "low16");
    struct Err { double sq = 0, ref = 0, abs_sum = 0, max = 0; std::size_t n = 0, nonfinite = 0; };
    const auto add = [](Err& e, double ref, double got) {
        if (!std::isfinite(got) || !std::isfinite(ref)) { ++e.nonfinite; return; }
        const double abs = std::fabs(got - ref);
        e.abs_sum += abs; e.max = std::max(e.max, abs);
        e.sq += (got - ref) * (got - ref); e.ref += ref * ref; ++e.n;
    };
    Err low, low16e, inj, out, kernel, operand, fp16_low;
    std::size_t pad = 0;
    std::vector<double> lows(kRank), dev_low(kRank), dev16(kRank), host16(kRank);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* x = f.n.data() + static_cast<std::size_t>(r) * kNormalizedStride / 4U;
        const std::size_t base = static_cast<std::size_t>(r) * kNormalizedStride;
        for (std::uint32_t k = 0; k < kRank; ++k) {
            double dot = 0.0;
            for (std::uint32_t j = 0; j < kWidth; ++j) {
                const float w = f.down_f[static_cast<std::size_t>(k) * kWidth + j];
                dot = f32_oracle ? std::fma(x[j], w, static_cast<float>(dot)) : dot + static_cast<double>(x[j]) * w;
            }
            const double scaled = dot / kStreams;
            lows[k] = scaled * sigmoid(scaled);
            float got = 0.0F;
            if (tail_skipped) got = static_cast<float>(low16[static_cast<std::size_t>(r) * kRank + k]);
            else std::memcpy(&got, &an[base + (kWidth + k) * 4U], 4U);
            add(low, lows[k], got);
            dev_low[k] = got;
            dev16[k] = static_cast<double>(low16[static_cast<std::size_t>(r) * kRank + k]);
            host16[k] = static_cast<double>(static_cast<_Float16>(lows[k]));
            add(low16e, lows[k], dev16[k]);
        }
        // Bytes past the low values (past the features when the FP32 low tail is skipped) keep their poison.
        for (std::size_t b = base + (kWidth + (tail_skipped ? 0U : kRank)) * 4U; b < base + kNormalizedStride; ++b) pad += an[b] != 0xa5U;
        for (std::uint32_t s = 0; s < kStreams; ++s) {
            double dot = 0.0;
            for (std::uint32_t j = 0; j < kWidth; ++j) dot += static_cast<double>(x[j]) * f.inject_f[static_cast<std::size_t>(s) * kWidth + j];
            float got = 0.0F;
            std::memcpy(&got, &ai[r * kInjectionStride + s * 4U], 4U);
            add(inj, 2.0 * sigmoid(dot / kStreams), got);
        }
        for (std::size_t b = r * kInjectionStride + kStreams * 4U; b < (r + 1U) * kInjectionStride; ++b) pad += ai[b] != 0xa5U;
        const std::size_t e = bf16 ? 2U : 4U;
        for (std::uint32_t h = 0; h < kHidden; ++h) {
            double mixed = 0.0, mixed_kernel = 0.0, mixed_fp16 = 0.0;
            for (std::uint32_t s = 0; s < kStreams; ++s) {
                double dot = 0.0, dot_kernel = 0.0, dot_fp16 = 0.0;
                const std::size_t at = (static_cast<std::size_t>(s) * kHidden + h) * kRank;
                const float *u = f.up_f.data() + at, *u16 = f.up16_f.data() + at;
                for (std::uint32_t k = 0; k < kRank; ++k) {
                    dot = f32_oracle ? std::fma(static_cast<float>(lows[k]), u[k], static_cast<float>(dot)) : dot + lows[k] * u[k];
                    dot_kernel += q8_bf16 ? dev_low[k] * u[k] : dev16[k] * u16[k];
                    dot_fp16 += host16[k] * u16[k];
                }
                const double xv = x[s * kHidden + h];
                mixed += xv * sigmoid(dot);
                mixed_kernel += xv * sigmoid(dot_kernel);
                mixed_fp16 += xv * sigmoid(dot_fp16);
            }
            const double got = to_float(&ao[r * f.output_stride + h * e], bf16);
            add(out, mixed / kStreams, got);
            add(kernel, mixed_kernel / kStreams, got);
            add(operand, mixed / kStreams, mixed_kernel / kStreams);
            add(fp16_low, mixed / kStreams, mixed_fp16 / kStreams);
        }
        for (std::size_t b = r * f.output_stride + kHidden * e; b < (r + 1U) * f.output_stride; ++b) pad += ao[b] != 0xa5U;
    }
    const auto rel = [](const Err& e) { return e.ref > 0 ? std::sqrt(e.sq / e.ref) : std::sqrt(e.sq); };
    std::cout << "prompt geometry rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << " projection " << projection
              << " output " << output << (q8_injection ? " q8-injection" : " f32-injection") << ": low rel " << rel(low)
              << " low16 " << rel(low16e) << " | injection rel " << rel(inj) << " | output rel " << rel(out) << " kernel "
              << rel(kernel) << " operand " << rel(operand) << " fp16-low " << rel(fp16_low) << " | nonfinite "
              << low.nonfinite + inj.nonfinite + out.nonfinite + kernel.nonfinite << " padding " << pad << '\n';
    if (f32_oracle) {
        std::cout << "hc " << (q8_bf16 ? "Bf16CodeScaleK32" : "F16Product")
                  << " low max_abs=" << low.max << " mean_abs=" << low.abs_sum / static_cast<double>(low.n)
                  << " output max_abs=" << out.max << " mean_abs=" << out.abs_sum / static_cast<double>(out.n) << '\n';
    }
    if (pad || low.nonfinite + low16e.nonfinite + inj.nonfinite + out.nonfinite + kernel.nonfinite || !low.n || !inj.n || !out.n ||
        rel(low) > 2e-2 || rel(low16e) > 2e-2 || rel(inj) > 2e-2 || rel(kernel) > 4e-3 ||
        rel(out) > std::max(2e-2, rel(operand) + 4e-3))
        throw std::runtime_error("prompt-geometry WMMA HC kernels outside the error bound or touched padding");
}
// Two forms on the same inputs: every written byte equal.
void compare_forms(std::uint32_t rows, bool bf16, unsigned flavor, std::pair<unsigned, unsigned> a, bool a_q8,
    std::pair<unsigned, unsigned> b, bool b_q8, hipStream_t stream) {
    Fixture f(rows, bf16, flavor, 4242U + rows + flavor);
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(config(bf16), f.views(a_q8), a.first, a.second, stream);
    check(hipStreamSynchronize(stream), "prompt geometry form a");
    const auto expected = f.written();
    f.reset(0xa5);
    strix::testing::enqueue_wide_hyper_rows_test(config(bf16), f.views(b_q8), b.first, b.second, stream);
    check(hipStreamSynchronize(stream), "prompt geometry form b");
    const auto actual = f.written();
    std::size_t differ = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) differ += expected[i] != actual[i];
    std::cout << "prompt geometry rows " << rows << (bf16 ? " bf16" : " fp32") << " flavor " << flavor << " forms " << a.first << '/'
              << a.second << (a_q8 ? " q8" : "") << " vs " << b.first << '/' << b.second << (b_q8 ? " q8" : "") << ": "
              << expected.size() << " bytes, differ " << differ << '\n';
    if (differ) throw std::runtime_error("prompt-geometry WMMA HC forms differ");
}
void compare_recompute(std::uint32_t rows, bool combine, bool mirror, hipStream_t stream) {
    Fixture f(rows, true, 0U, 812U + rows);
    constexpr std::size_t stream_bytes = kWidth * sizeof(std::uint16_t);
    constexpr std::size_t hidden_bytes = kHidden * sizeof(std::uint16_t);
    const std::size_t pitch = stream_bytes + (mirror ? 0U : 128U);
    Buffer hyper(rows * pitch), hidden(rows * hidden_bytes), routed(hidden.n), combined(hidden.n);
    Buffer gates(rows * kStreams * sizeof(float)), norm(kWidth * sizeof(float)), inverse(gates.n);
    const auto make_bf16 = [](std::size_t bytes, unsigned seed) {
        std::vector<std::uint16_t> result(bytes / sizeof(std::uint16_t));
        std::mt19937 rng(seed);
        for (auto& x : result)
            x = static_cast<std::uint16_t>(0x3e00U | (rng() & 0x80ffU));
        return result;
    };
    const auto hyper_host = make_bf16(hyper.n, 813U);
    hidden.upload(make_bf16(hidden.n, 814U));
    routed.upload(make_bf16(routed.n, 815U));
    gates.upload(std::vector<float>(rows * kStreams, 0.75F));
    std::vector<float> weights(kWidth);
    for (unsigned i = 0; i < kWidth; ++i) weights[i] = 0.5F + static_cast<float>(i % 19U) / 32.0F;
    norm.upload(weights);
    const auto run = [&](bool recompute, bool corrupt = false) {
        f.reset(0xa5U);
        hyper.upload(hyper_host);
        strix::testing::Qpf2kInjectNormTestViews v{};
        v.hyper = hyper.p; v.hyper_stride = pitch;
        v.hidden = hidden.p; v.hidden_stride = hidden_bytes;
        if (combine) {
            v.routed = routed.p; v.routed_stride = hidden_bytes;
            v.combined = combined.p; v.combined_stride = hidden_bytes;
        }
        v.gates = static_cast<const float*>(gates.p); v.gates_stride = kStreams * sizeof(float);
        v.streams = hyper.p; v.streams_stride = pitch;
        v.normalized = static_cast<float*>(f.normalized.p); v.normalized_stride = kNormalizedStride;
        v.norm = static_cast<const float*>(norm.p); v.rows = rows;
        v.recompute_inverse = recompute ? static_cast<float*>(inverse.p) : nullptr;
        // Distinct canaries catch missing low16, residual or inverse stores.
        const int poison = recompute ? 0x5a : 0xa5;
        if (combine) check(hipMemsetAsync(combined.p, poison, combined.n, stream), "poison prompt recompute residual");
        check(hipMemsetAsync(inverse.p, poison, inverse.n, stream), "poison prompt recompute inverse");
        check(hipMemsetAsync(const_cast<void*>(strix::testing::wide_hyper_rows_test_low16()), poison,
            rows * kRank * sizeof(_Float16), stream), "poison prompt recompute low16");
        strix::testing::enqueue_qpf2k_inject_norm_test(config(true), v, false, stream);
        if (corrupt) check(hipMemsetAsync(inverse.p, 0, inverse.n, stream), "corrupt prompt recompute inverse");
        auto views = f.views(true);
        if (recompute) {
            views.recompute_input = mirror ? f.normalized.p : hyper.p;
            views.recompute_stride = mirror ? kNormalizedStride : pitch;
            views.recompute_inverse = v.recompute_inverse;
            views.recompute_norm = v.norm;
        }
        strix::testing::enqueue_wide_hyper_rows_test(config(true), views, 4U, 14U, stream);
        check(hipStreamSynchronize(stream), "prompt recompute transaction");
        auto written = f.written();
        const auto streams = hyper.download();
        const auto* original = reinterpret_cast<const unsigned char*>(f.n.data());
        for (std::size_t row = 0; row < rows; ++row) {
            const auto at = row * kNormalizedStride;
            const std::size_t copied = mirror ? stream_bytes : 0U;
            if (recompute && ((mirror && std::memcmp(&written[at], &streams[row * pitch], copied)) ||
                    std::memcmp(&written[at + copied], original + at + copied, 2U * stream_bytes - copied)))
                throw std::runtime_error("prompt recompute corrupted the mirror or wrote the FP32 norm image");
            std::memset(&written[at], 0, 2U * stream_bytes);
        }
        written.insert(written.end(), streams.begin(), streams.end());
        if (combine) {
            const auto residual = combined.download();
            written.insert(written.end(), residual.begin(), residual.end());
        }
        const auto low_offset = written.size();
        written.resize(low_offset + rows * kRank * sizeof(_Float16));
        check(hipMemcpy(written.data() + low_offset, strix::testing::wide_hyper_rows_test_low16(),
            written.size() - low_offset, hipMemcpyDeviceToHost), "prompt recompute low16");
        return written;
    };
    const auto reference = run(false);
    if (reference != run(true)) throw std::runtime_error("prompt recompute byte mismatch");
    if (rows == 33U && combine && mirror && reference == run(true, true))
        throw std::runtime_error("prompt recompute ignored an invalid inverse");
    std::cout << "prompt recompute exact rows " << rows << " combine " << combine << " mirror " << mirror << '\n';
}

void fixtures(hipStream_t stream) {
    for (const bool bf16 : {true, false})
        for (const std::uint32_t rows : {8U, 40U, 264U})
            for (const unsigned flavor : {0U, 2U}) {
                compare_reference(rows, bf16, flavor, 2U, 2U, false, stream);
                compare_reference(rows, bf16, flavor, 4U, 14U, false, stream);
                compare_reference(rows, bf16, flavor, 4U, 14U, true, stream);
            }
    for (const std::uint32_t rows : {40U, 2048U}) {
        compare_forms(rows, true, 0U, {2U, 2U}, false, {4U, 2U}, false, stream);
        compare_forms(rows, true, 0U, {4U, 2U}, false, {4U, 2U}, true, stream);
        compare_forms(rows, false, 2U, {2U, 2U}, false, {4U, 2U}, true, stream);
    }
    std::cout << "prompt-geometry WMMA HC kernels within the error bound: ok\n";
}
}  // namespace prompt_geometry
}  // namespace

int main(int argc, char** argv) try {
    bool prompt_recompute = false;
    bool recompute = false, timing = false, trace = false, arm = false, reuse = false, prompt_geometry_only = false, time_out16_only = false;
    bool q8_operand = false, down_i8 = false, inject_norm_only = false;
    unsigned site = 1U, output = 14U;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--inverse-reuse") { recompute = true; reuse = true; }
        else if (arg == "--inverse-reuse-time") { recompute = true; reuse = true; timing = true; }
        else if (arg == "--inverse-reuse-trace") { recompute = true; reuse = true; trace = true; }
        else if (arg == "--recompute-norm") recompute = true;
        else if (arg == "--q8-operand") q8_operand = true;
        else if (arg == "--down-i8") down_i8 = true;
        else if (arg == "--inject-norm-fixtures") inject_norm_only = true;
        else if (arg == "--prompt-geometry") prompt_geometry_only = true;
        else if (arg == "--prompt-recompute") prompt_recompute = true;
        else if (arg == "--time-out16") time_out16_only = true;
        else if (arg == "--time") { recompute = true; timing = true; }
        else if (arg == "--trace") { recompute = true; trace = true; }
        else if (arg == "--site" && i + 1 < argc) site = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (arg == "--output" && i + 1 < argc) output = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (arg == "--arm" && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value != "off" && value != "on") throw std::invalid_argument("--arm must be off or on");
            arm = value == "on";
        } else throw std::invalid_argument("unknown or incomplete HC fixture argument: " + arg);
    }
    if (site > 2U || (output != 7U && output != 14U) || (trace && timing))
        throw std::invalid_argument("HC recompute requires --site 0|1|2, --output 7|14 and one execution mode");
    const char* configured_rows = ::strix::levers::raw("STRIX_HC_WIDE_BENCH_ROWS");
    const auto pool_rows = configured_rows ? static_cast<std::uint32_t>(std::stoul(configured_rows)) : 8192U;
    if (down_i8) strix::reserve_hyper_mix_prefill_pools(2056U, false);
    else strix::reserve_hyper_mix_prefill_pools(std::max(recompute ? 16384U : 8224U, pool_rows));
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    if (down_i8) {
        for (unsigned rows : {136U, 2056U}) check_down_i8(rows, stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (prompt_recompute) {
        for (const unsigned rows : {16U, 33U, 264U})
            for (const bool combine : {false, true})
                for (const bool mirror : {false, true})
                    prompt_geometry::compare_recompute(rows, combine, mirror, stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (q8_operand) {
        for (const bool bf16 : {true, false})
            for (const bool candidate : {false, true})
                prompt_geometry::compare_reference(40U, bf16, 0U, 2U, 2U, true, stream, candidate, true);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (time_out16_only) {
        const Fixture flash(8192U, true, 4U, 99U);
        time_out16("flash-next 2560/4/320", config(true), flash.views(), 4U, true, stream);
        const prompt_geometry::Fixture qwen(8192U, true, 0U, 4242U);
        time_out16("prompt 2048/4/256", prompt_geometry::config(true), qwen.views(false), 2U, false, stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    // --prompt-geometry: only the prompt-only WMMA geometry fixtures (hidden 2048, 4 streams, rank 256).
    if (prompt_geometry_only) {
        // The Flash-Next fast forms (projection 2, output 2) on the same metric (norm-wise RMS relative, against the
        // FP32 reference forms), flavors 0 and 2, for comparison with the prompt geometry's lines.
        for (const bool bf16 : {true, false})
            for (const std::uint32_t rows : {8U, 40U, 264U})
                for (const unsigned flavor : {0U, 2U}) compare_fast(rows, bf16, flavor, stream, 2U);
        prompt_geometry::fixtures(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (reuse) {
        std::cout << std::setprecision(9);
        if (output != 14U) throw std::invalid_argument("inverse reuse requires --output 14");
        if (trace) {
            RecomputeFixture f(16384U, site, 0U, false, 1e-6F);
            f.reset(); f.enqueue(true, arm ? 15U : 14U, 0U, stream);
            check(hipStreamSynchronize(stream), "inverse reuse trace drain");
        } else if (timing) time_inverse_reuse(site, stream);
        else fixtures_inverse_reuse(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (recompute) {
        if (trace) {
            RecomputeFixture f(16384U, site, 0U, false, 1e-6F);
            f.reset(); f.enqueue(arm, output, output == 7U ? 3U : 0U, stream);
            check(hipStreamSynchronize(stream), "recompute trace drain");
        } else if (timing) time_recompute_norm(site, output, stream);
        else fixtures_recompute_norm(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (::strix::levers::raw("STRIX_HC_OUT16_FIXTURES_ONLY")) {
        fixtures_out16(stream);
        if (::strix::levers::raw("STRIX_HC_WIDE_BENCH")) bench_out16(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    // STRIX_HC_WIDE_LOWBAND_FIXTURES_ONLY=1: only the STRIX_QPF2K_HC_LOWBAND fixtures (then the bench if requested).
    if (::strix::levers::raw("STRIX_HC_WIDE_LOWBAND_FIXTURES_ONLY")) {
        fixtures_lowband(stream);
        if (::strix::levers::raw("STRIX_HC_WIDE_BENCH")) bench(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    // STRIX_HC_WIDE_V3_FIXTURES_ONLY=1: only the output v3 fixtures (then the bench if requested).
    if (::strix::levers::raw("STRIX_HC_WIDE_V3_FIXTURES_ONLY")) {
        fixtures_v3(stream);
        if (::strix::levers::raw("STRIX_HC_WIDE_BENCH")) bench(stream);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (inject_norm_only) {
        const auto qwen4 = prompt_geometry::config(true);
        for (const std::uint32_t rows : {16U, 24U, 264U})
            for (const bool combine : {false, true})
                for (const bool in_place : {false, true})
                    for (unsigned flavor = 0; flavor < 5U; ++flavor)
                        compare_inject_norm(rows, combine, in_place, flavor, stream, qwen4);
        compare_inject_norm(8192U, true, true, 2U, stream, qwen4);
        compare_inject_norm(16U, false, false, 1U, stream, qwen4, true);
        compare_inject_norm(24U, true, true, 3U, stream, qwen4, true);
        compare_inject_norm(264U, true, false, 2U, stream, qwen4, true);
        for (const std::uint32_t rows : {16U, 264U})
            for (unsigned form = 0; form < 4U; ++form)
                for (unsigned flavor = 0; flavor < 4U; ++flavor)
                    compare_inject_merge_norm(rows, form, flavor % 2U == 1U, flavor, 8U, stream, qwen4);
        compare_inject_merge_norm(24U, 2U, true, 3U, 1U, stream, qwen4, true);
        compare_inject_merge_norm(40U, 1U, false, 1U, 8U, stream, qwen4, true);
        compare_inject_merge_norm(40U, 3U, true, 1U, 8U, stream, qwen4, true);
        check(hipStreamDestroy(stream), "stream");
        return 0;
    }
    if (!::strix::levers::raw("STRIX_HC_WIDE_BENCH_ONLY")) {
        for (const bool bf16 : {true, false})
            for (const std::uint32_t rows : {8U, 40U, 264U})
                for (unsigned flavor = 0; flavor < 3U; ++flavor) {
                    compare(rows, bf16, flavor, 1U, 0U, stream);
                    compare(rows, bf16, flavor, 1U, 1U, stream);
                }
        compare(2048U, true, 0U, 1U, 1U, stream);
        std::cout << "wide HC kernels == reference forms: ok\n";
        // STRIX_QPF2K_HC output (seam kernel 4 = the engine's v2 form; 3, 5, 6 = the v1 / blocks of 4 / blocks of 10 forms the bench
        // also times) == the reference forms; folded inject (+ combine) + norm == the window kernel.
        for (const bool bf16 : {true, false})
            for (const std::uint32_t rows : {8U, 40U, 264U})
                for (unsigned flavor = 0; flavor < 3U; ++flavor) compare(rows, bf16, flavor, 1U, 4U, stream);
        compare(2048U, true, 0U, 1U, 4U, stream);
        compare(8192U, true, 2U, 1U, 4U, stream);
        for (const unsigned form : {3U, 5U, 6U}) { compare(264U, true, 1U, 1U, form, stream); compare(8192U, true, 2U, 1U, form, stream); }
        // STRIX_QPF2K_HC projection (seam kernel 4 = the engine's v2 form; 3 = v1) == the WMMA projection it replaces
        // (kernel 2): low values, injection, and through the lane-chain output every output byte.
        for (const bool bf16 : {true, false})
            for (const std::uint32_t rows : {8U, 40U, 264U, 2048U})
                for (const unsigned flavor : {0U, 1U, 2U, 3U}) {
                    compare(rows, bf16, flavor, 4U, 1U, stream, 2U, 1U);
                    // The WMMA output reads the FP16 low values (low16): its bytes cover the projection's low16 stores.
                    if (flavor != 1U) compare(rows, bf16, flavor, 4U, 2U, stream, 2U, 2U);
                }
        compare(8192U, true, 0U, 4U, 1U, stream, 2U, 1U);
        compare(8192U, true, 0U, 4U, 4U, stream, 2U, 1U);
        compare(8192U, true, 3U, 3U, 1U, stream, 2U, 1U);
        for (const std::uint32_t rows : {8U, 40U, 264U, 2048U})
            for (const bool combine : {false, true})
                for (const bool in_place : {false, true})
                    for (unsigned flavor = 0; flavor < 5U; ++flavor) compare_inject_norm(rows, combine, in_place, flavor, stream);
        compare_inject_norm(8192U, true, true, 2U, stream);
        compare_inject_norm(8192U, false, true, 0U, stream);
        for (unsigned form = 0; form < 4U; ++form)
            for (unsigned flavor = 0; flavor < 4U; ++flavor)
                compare_inject_merge_norm(40U, form, flavor % 2U == 0U, flavor, flavor == 2U ? 1U : 8U, stream, config(true));
        // Non-finite scales and inputs: the qpf2k output against the wide2 output it replaces (same chains, so NaN payloads too).
        for (const bool bf16 : {true, false}) for (const std::uint32_t rows : {40U, 264U}) compare(rows, bf16, 3U, 1U, 4U, stream, 1U, 1U);
        for (const unsigned form : {3U, 5U, 6U}) compare(264U, true, 3U, 1U, form, stream, 1U, 1U);
        // Packed coefficients vs the output kernel's own expression, every flavor of scales.
        for (unsigned flavor = 0; flavor < 4U; ++flavor) {
            std::mt19937 rng(91U + flavor);
            const auto up = q8_weights(kStreams * kHidden, kRank, flavor, rng);
            Buffer u(up.size()), pa(static_cast<std::size_t>(kRank) * kHidden * 16U), re(static_cast<std::size_t>(kRank) * kHidden * 16U);
            u.upload(up);
            check(hipMemset(pa.p, 0xa5, pa.n), "poison"); check(hipMemset(re.p, 0x5a, re.n), "poison");
            check(hipDeviceSynchronize(), "poison drain");
            strix::testing::enqueue_qpf2k_coef_test(u.p, kHidden, pa.p, re.p, stream);
            check(hipStreamSynchronize(stream), "coefficients");
            const auto a = pa.download(), b = re.download();
            std::size_t differ = 0;
            for (std::size_t i = 0; i < a.size(); ++i) differ += a[i] != b[i];
            std::cout << "qpf2k coefficients flavor " << flavor << ": " << a.size() << " bytes, differ " << differ << '\n';
            if (differ) throw std::runtime_error("qpf2k packed coefficients differ from the output kernel's expression");
        }
        fixtures_v3(stream);
        fixtures_lowband(stream);
        std::cout << "qpf2k HC kernels == reference forms: ok\n";
    }
    if (!::strix::levers::raw("STRIX_HC_WIDE_BENCH_ONLY")) {
        // Flavor 1 has FP16-overflowing effective weights (scale 65504); the fast kernels run on flavors 0 and 2.
        for (const bool bf16 : {true, false})
            for (const std::uint32_t rows : {8U, 40U, 264U, 2048U})
                for (const unsigned flavor : {0U, 2U})
                    for (const unsigned output_mode : {1U, 2U}) compare_fast(rows, bf16, flavor, stream, output_mode);
        std::cout << "fast HC kernels within the error bound: ok\n";
        for (const std::uint32_t rows : {40U, 2048U, 8192U}) compare_half(rows, true, 0U, stream);
        compare_half(264U, false, 2U, stream);
        compare_fast(8192U, true, 0U, stream, 1U);
        std::cout << "FP16-input HC projection == FP32-input form: ok\n";
        prompt_geometry::fixtures(stream);
    }
    if (::strix::levers::raw("STRIX_HC_WIDE_BENCH") || ::strix::levers::raw("STRIX_HC_WIDE_BENCH_ONLY")) bench(stream);
    check(hipStreamDestroy(stream), "stream");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "wide HC fixture failed: " << e.what() << '\n';
    return 1;
}
