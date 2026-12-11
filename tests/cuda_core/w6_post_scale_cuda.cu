// CUDA W6 (q6p32) row-weight fixture: default (EXACT bf16(scale * code)) and post-scale policies against FP64.
// Usage: strix-cuda-w6-post-scale-test [--bench]. Exit 77 unless device 0 is sm_120 (pin the PRO by UUID).
#include "cuda/core/lowprec/row_weight.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace lp = strix::lowprec;
namespace gpu = strix::cuda::core::lowprec;
namespace q6p = strix::q6p;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

std::uint16_t bf16_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}
float bf16_value(std::uint16_t h) {
    const std::uint32_t u = std::uint32_t{h} << 16U;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
float f16_value(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m | 1024), e - 25);
    return (h & 0x8000U) ? -v : v;
}

struct Case {
    unsigned m, n, k, splits;
};

struct Result {
    double max_err = 0, mean_err = 0;
    float ms = 0;
};

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    lp::DeviceCaps caps{};
    check(gpu::gemm_q_device(caps), "caps");
    // RTX PRO (sm_120) only: never another device of the host.
    if (!caps.supports(lp::MatrixClass::bf16) || caps.device != lp::Device::sm_120) return 77;
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "props");
    const unsigned units = static_cast<unsigned>(prop.multiProcessorCount);
    const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
    std::printf("device %s units %u\n", prop.name, units);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    std::mt19937 rng(20261205U);
    int failures = 0;
    for (const Case c : {Case{1, 4096, 4096, 4}, Case{8, 4096, 4096, 4}, Case{64, 4096, 4096, 1}, Case{64, 2048, 4096, 4},
                         Case{3, 1000, 2048, 2}}) {
        // Weights: codes in [-32, 31], FP16 scales, packed as q6p32 (q6p_registry.hpp layout).
        const auto row_bytes = q6p::q6p32_bytes(1, c.k);
        std::vector<std::uint8_t> packed(row_bytes * c.n, 0U);
        std::vector<double> weight(std::size_t{c.n} * c.k);
        std::uniform_int_distribution<int> code(-32, 31), mant(0, 1023), expo(3, 12);
        for (unsigned r = 0; r < c.n; ++r) {
            auto* row = packed.data() + std::size_t{r} * row_bytes;
            for (unsigned b = 0; b < c.k / 32U; ++b) {
                const auto h = static_cast<std::uint16_t>((expo(rng) << 10) | mant(rng) | (rng() & 1U ? 0x8000U : 0U));
                const auto off = q6p::block_offsets(c.k, b);
                std::memcpy(row + off.d, &h, 2);
                for (unsigned e = 0; e < 32; ++e) {
                    const int q = code(rng);
                    weight[std::size_t{r} * c.k + b * 32U + e] = static_cast<double>(f16_value(h)) * q;
                    const unsigned v = static_cast<unsigned>(q + 32), i = e % 8U;
                    row[off.qs + 4U * (e / 8U) + (i % 4U)] |= static_cast<std::uint8_t>((v & 15U) << (i < 4U ? 0U : 4U));
                    row[off.qh + 4U * (e / 16U) + (e % 4U)] |= static_cast<std::uint8_t>((v >> 4U) << (2U * ((e % 16U) / 4U)));
                }
            }
        }
        std::normal_distribution<float> act(0.0F, 1.0F);
        std::vector<std::uint16_t> a(std::size_t{c.m} * c.k);
        for (auto& x : a) x = bf16_bits(act(rng));
        std::vector<double> ref(std::size_t{c.m} * c.n, 0.0);
        for (unsigned i = 0; i < c.m; ++i)
            for (unsigned j = 0; j < c.n; ++j) {
                double s = 0;
                for (unsigned kk = 0; kk < c.k; ++kk)
                    s += static_cast<double>(bf16_value(a[std::size_t{i} * c.k + kk])) * weight[std::size_t{j} * c.k + kk];
                ref[std::size_t{i} * c.n + j] = s;
            }
        void *dw, *da, *dout, *dscratch;
        const auto plan = lp::row_weight_plan(c.m, c.n, c.k, c.splits);
        check(cudaMalloc(&dw, packed.size()), "w");
        check(cudaMalloc(&da, a.size() * 2U), "a");
        check(cudaMalloc(&dout, ref.size() * 4U), "out");
        check(cudaMalloc(&dscratch, plan.scratch_bytes + 4U), "scratch");
        check(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice), "w copy");
        check(cudaMemcpy(da, a.data(), a.size() * 2U, cudaMemcpyHostToDevice), "a copy");
        const q6p::Tensor tensor{static_cast<const unsigned char*>(dw), c.n, c.k, q6p::Kind::q6p32};
        Result result[2];
        gpu::RowWeightLaunch launch[2];
        for (unsigned p = 0; p < 2; ++p) {
            gpu::W6ScalePolicy policy{};
            if (p == 1U) policy = {gpu::detail::W6Scale::post, gpu::detail::W6Scale::post};
            check(gpu::prepare_q6p_row_weight(plan, caps, false, launch[p], 2U * units, false, units, policy), "prepare");
        }
        const auto run = [&](unsigned p) {
            lp::GemmQArgs args{.a = {.data = da, .row_stride_bytes = 2U * c.k}, .output = {.data = dout},
                               .m = c.m, .n = c.n, .k = c.k};
            check(gpu::enqueue_q6p_row_weight(launch[p], tensor,
                args, {static_cast<float*>(dscratch), plan.scratch_bytes / 4U + 1U}, stream, lp::RowWeightEpilogue::raw, 0.0F),
                "enqueue");
        };
        for (unsigned p = 0; p < 2; ++p) {
            check(cudaMemset(dout, 0xFF, ref.size() * 4U), "poison");
            run(p);
            check(cudaStreamSynchronize(stream), "sync");
            std::vector<float> out(ref.size());
            check(cudaMemcpy(out.data(), dout, out.size() * 4U, cudaMemcpyDeviceToHost), "out copy");
            for (std::size_t i = 0; i < out.size(); ++i) {
                const double e = std::fabs(static_cast<double>(out[i]) - ref[i]);
                if (!(e == e)) { result[p].max_err = std::numeric_limits<double>::infinity(); continue; }
                result[p].max_err = std::fmax(result[p].max_err, e);
                result[p].mean_err += e;
            }
            result[p].mean_err /= static_cast<double>(out.size());
        }
        if (bench) {
            cudaEvent_t t0, t1;
            check(cudaEventCreate(&t0), "ev");
            check(cudaEventCreate(&t1), "ev");
            constexpr int reps = 500;
            for (int round = 0; round < 4; ++round)  // ABAB, keep the last pair
                for (unsigned p = 0; p < 2; ++p) {
                    for (int w = 0; w < 20; ++w) run(p);
                    check(cudaEventRecord(t0, stream), "rec");
                    for (int r = 0; r < reps; ++r) run(p);
                    check(cudaEventRecord(t1, stream), "rec");
                    check(cudaEventSynchronize(t1), "sync");
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
                    result[p].ms = round == 0 ? ms / reps : std::fmin(result[p].ms, ms / reps);
                }
        }
        const bool pass = result[1].max_err <= result[0].max_err && result[1].mean_err <= result[0].mean_err;
        failures += !pass;
        std::printf("m=%u n=%u k=%u splits=%u | pre max=%.3e mean=%.3e %.2f us | post max=%.3e mean=%.3e %.2f us | %s | %s / %s\n",
                    c.m, c.n, c.k, c.splits, result[0].max_err, result[0].mean_err, result[0].ms * 1e3F,
                    result[1].max_err, result[1].mean_err, result[1].ms * 1e3F, pass ? "PASS" : "FAIL",
                    gpu::row_weight_execution_identity(launch[0], lp::RowWeightEpilogue::raw).c_str(),
                    gpu::row_weight_execution_identity(launch[1], lp::RowWeightEpilogue::raw).c_str());
        cudaFree(dw);
        cudaFree(da);
        cudaFree(dout);
        cudaFree(dscratch);
    }
    return failures == 0 ? 0 : 1;
}
