// No-model fixture of lossless banded BF16 rows (weight_decode::Format::bf16_band128) in the shared tight-row sweep
// (dense_linear::enqueue_tight_rows), against the plain BF16 rows of the same matrix through the same entry point.
// Checks: the FP32 outputs are bit-identical (memcmp) at 1, 2, 4, 8 and 16 rows for every shape, including matrices
// with escape blocks. Then timings: each pass walks >= 512 MiB of distinct copies (DRAM, not the last-level cache);
// "logical" GB/s counts BF16 bytes (N K 2), "image" GB/s the banded bytes actually read.
// Usage: strix-hip-bf16-band-rows-fixture [N K ...]  (K a multiple of 128; default 3072 2304  1024 2304  2304 3072
//        9216 2304  2304 9216)
// Output: "check N=.. K=.. rows=.. PASS|FAIL", "bench fmt=bf16|band N=.. K=.. rows=.. bytes=.. us=.. GBps=.. logical=..",
//         then "bf16 band fixture PASS|FAIL".
#include "core/dense_linear.hpp"
#include "strix/weight/formats/bf16_exponent_band.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace wd = strix::core::weight_decode;
namespace dl = strix::core::dense_linear;
namespace band = strix::weight::bf16_band;

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

std::uint16_t to_bf16(float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16U); }

struct Copies {
    std::uint8_t* w{};
    std::size_t stride{}, copies{};
};
Copies upload(const std::uint8_t* bytes, std::size_t size) {
    Copies d;
    d.stride = (size + 255U) / 256U * 256U;
    d.copies = std::max<std::size_t>(2U, (std::size_t(512) << 20U) / d.stride + 1U);
    ok(hipMalloc(&d.w, d.copies * d.stride), "malloc w");
    ok(hipMemcpy(d.w, bytes, size, hipMemcpyHostToDevice), "copy w");
    for (std::size_t done = 1; done < d.copies;) {
        const std::size_t step = std::min(done, d.copies - done);
        ok(hipMemcpy(d.w + done * d.stride, d.w, step * d.stride, hipMemcpyDeviceToDevice), "replicate w");
        done += step;
    }
    return d;
}

template <wd::Format F>
hipError_t run(const std::uint8_t* w, std::size_t pitch, unsigned n, unsigned k, const float* x, float* y,
               unsigned rows) {
    return dl::enqueue_tight_rows<F>(dl::View{w, k, n, pitch}, x, y, rows, nullptr);
}

template <class Run>
double time_us(std::size_t copies, const Run& launch) {
    hipEvent_t a, b;
    ok(hipEventCreate(&a), "event");
    ok(hipEventCreate(&b), "event");
    for (std::size_t c = 0; c < copies; ++c) ok(launch(c), "warm");
    constexpr int passes = 3;
    ok(hipEventRecord(a, nullptr), "record");
    for (int it = 0; it < passes; ++it)
        for (std::size_t c = 0; c < copies; ++c) ok(launch(c), "run");
    ok(hipEventRecord(b, nullptr), "record");
    ok(hipEventSynchronize(b), "sync");
    float ms = 0.0F;
    ok(hipEventElapsedTime(&ms, a, b), "elapsed");
    ok(hipEventDestroy(a), "event");
    ok(hipEventDestroy(b), "event");
    return double(ms) * 1000.0 / double(passes * copies);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<unsigned> shapes{3072, 2304, 1024, 2304, 2304, 3072, 9216, 2304, 2304, 9216};
    if (argc > 1) {
        shapes.clear();
        for (int i = 1; i < argc; ++i) shapes.push_back(static_cast<unsigned>(std::strtoul(argv[i], nullptr, 10)));
    }
    if (shapes.size() % 2U != 0U) return 64;
    bool pass = true;
    std::mt19937 random(7U);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    for (std::size_t s = 0; s < shapes.size(); s += 2U) {
        const unsigned n = shapes[s], k = shapes[s + 1U];
        if (n == 0U || k == 0U || k % 128U != 0U) return 64;
        std::vector<std::uint16_t> w(std::size_t{n} * k);
        for (std::size_t i = 0; i < w.size(); ++i) {
            float v = normal(random);
            if (i % 4099U == 0U) v *= 4096.0F;  // a wide block now and then: escape table in use
            if (i % 8191U == 0U) v = 0.0F;
            w[i] = to_bf16(v);
        }
        const auto image = band::pack_matrix(w, n, k);
        if (image.bytes.empty()) return 3;
        const std::size_t plain_bytes = w.size() * 2U;
        const Copies plain = upload(reinterpret_cast<const std::uint8_t*>(w.data()), plain_bytes);
        const Copies banded = upload(image.bytes.data(), image.bytes.size());
        constexpr unsigned kMaxRows = 16U;
        std::vector<float> hx(std::size_t{kMaxRows} * k);
        for (auto& v : hx) v = normal(random) * 50.0F;
        float *x{}, *y0{}, *y1{};
        ok(hipMalloc(&x, hx.size() * sizeof(float)), "malloc x");
        ok(hipMalloc(&y0, std::size_t{kMaxRows} * n * sizeof(float)), "malloc y0");
        ok(hipMalloc(&y1, std::size_t{kMaxRows} * n * sizeof(float)), "malloc y1");
        ok(hipMemcpy(x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");
        for (const unsigned rows : {1U, 2U, 4U, 8U, 16U}) {
            ok(hipMemset(y0, 0xA5, std::size_t{kMaxRows} * n * sizeof(float)), "memset");
            ok(hipMemset(y1, 0x5A, std::size_t{kMaxRows} * n * sizeof(float)), "memset");
            ok(run<wd::Format::bf16>(plain.w, std::size_t{k} * 2U, n, k, x, y0, rows), "bf16");
            ok(run<wd::Format::bf16_band128>(banded.w, image.plan.pitch, n, k, x, y1, rows), "band");
            ok(hipDeviceSynchronize(), "sync");
            std::vector<float> a(std::size_t{rows} * n), b(a.size());
            ok(hipMemcpy(a.data(), y0, a.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y0");
            ok(hipMemcpy(b.data(), y1, b.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y1");
            const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            pass = pass && same;
            std::printf("check N=%u K=%u rows=%u escapes=%zu bits/weight=%.3f %s\n", n, k, rows, image.plan.escapes,
                        image.plan.bits_per_weight(), same ? "PASS" : "FAIL");
        }
        for (const unsigned rows : {1U, 2U, 4U, 8U}) {
            const double t0 = time_us(plain.copies, [&](std::size_t c) {
                return run<wd::Format::bf16>(plain.w + c * plain.stride, std::size_t{k} * 2U, n, k, x, y0, rows);
            });
            const double t1 = time_us(banded.copies, [&](std::size_t c) {
                return run<wd::Format::bf16_band128>(banded.w + c * banded.stride, image.plan.pitch, n, k, x, y1, rows);
            });
            std::printf("bench fmt=bf16 N=%u K=%u rows=%u bytes=%zu us=%.2f GBps=%.1f logical=%.1f\n", n, k, rows,
                        plain_bytes, t0, double(plain_bytes) / t0 / 1e3, double(plain_bytes) / t0 / 1e3);
            std::printf("bench fmt=band N=%u K=%u rows=%u bytes=%zu us=%.2f GBps=%.1f logical=%.1f\n", n, k, rows,
                        image.bytes.size(), t1, double(image.bytes.size()) / t1 / 1e3, double(plain_bytes) / t1 / 1e3);
        }
        ok(hipFree(x), "free");
        ok(hipFree(y0), "free");
        ok(hipFree(y1), "free");
        ok(hipFree(plain.w), "free");
        ok(hipFree(banded.w), "free");
    }
    std::printf("bf16 band fixture %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
