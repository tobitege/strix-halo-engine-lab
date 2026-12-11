// No-model bench of the F9 gated delta one-row decode step (src/ops/recur/gated_delta_step.hpp): the block form and the
// `wave` trait with the GDN ScalarGate policy. Identity: chained steps on the same inputs must give bitwise equal state
// and core. Timing: interleaved ABAB rounds over `layers` separate states (default 30 x 2 MiB, larger than the MALL),
// so every call reads and writes its state from DRAM as in decode. Prints `gdn-step-bench ...` lines only.
// Build: hipcc --offload-arch=gfx1151 -O3 -std=c++20 -I src -I include scripts/bench/gdn/gdn_step_bench.hip
// Usage: gdn_step_bench [value_heads=32] [key_heads=16] [layers=30] [rounds=6] [iters=20]
#include "ops/recur/gated_delta_step.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace recur = strix::ops::recur;
using strix::RecurrentStateType;

#define CHECK(x)                                                                                            \
    do {                                                                                                    \
        const hipError_t e_ = (x);                                                                          \
        if (e_ != hipSuccess) {                                                                             \
            std::printf("gdn-step-bench error %s at %d: %s\n", #x, __LINE__, hipGetErrorString(e_));       \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

namespace {
constexpr std::uint32_t kD = recur::kStepThreads;

std::uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
float uniform(float lo, float hi) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return lo + (hi - lo) * static_cast<float>((rng_state >> 40U) & 0xFFFFFFU) / 16777216.0F;
}

void launch(bool wave, dim3 grid, const float* qkv, const float* beta, const float* gate, float* state, float* core,
            std::uint32_t key_heads, std::uint32_t value_heads) {
    if (wave)
        recur::gated_delta_step_wave_kernel<RecurrentStateType::f32, recur::ScalarGate><<<grid, kD>>>(
            qkv, beta, gate, state, core, key_heads, value_heads, kD, nullptr, recur::ScalarGate{});
    else
        recur::gated_delta_step_kernel<RecurrentStateType::f32, recur::ScalarGate><<<grid, kD>>>(
            qkv, beta, gate, state, core, key_heads, value_heads, kD, nullptr, recur::ScalarGate{});
}
}  // namespace

int main(int argc, char** argv) {
    const std::uint32_t value_heads = argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 32U;
    const std::uint32_t key_heads = argc > 2 ? static_cast<std::uint32_t>(std::atoi(argv[2])) : 16U;
    const std::uint32_t layers = argc > 3 ? static_cast<std::uint32_t>(std::atoi(argv[3])) : 30U;
    const int rounds = argc > 4 ? std::atoi(argv[4]) : 6;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 20;
    const dim3 grid(value_heads * (kD / recur::kStepValueTile));
    const std::size_t qkv_n = static_cast<std::size_t>(2U * key_heads + value_heads) * kD;
    const std::size_t state_n = static_cast<std::size_t>(value_heads) * kD * kD;
    const std::size_t core_n = static_cast<std::size_t>(value_heads) * kD;
    std::vector<float> h_qkv(qkv_n), h_beta(value_heads), h_gate(value_heads), h_state(state_n);
    float *qkv = nullptr, *beta = nullptr, *gate = nullptr, *core_a = nullptr, *core_b = nullptr;
    CHECK(hipMalloc(&qkv, qkv_n * sizeof(float)));
    CHECK(hipMalloc(&beta, value_heads * sizeof(float)));
    CHECK(hipMalloc(&gate, value_heads * sizeof(float)));
    CHECK(hipMalloc(&core_a, core_n * sizeof(float)));
    CHECK(hipMalloc(&core_b, core_n * sizeof(float)));
    std::vector<float*> states(layers + 1U, nullptr);
    for (auto& s : states) CHECK(hipMalloc(&s, state_n * sizeof(float)));

    // Identity: states[0] (block form) and states[1] (wave trait) start equal; 8 chained steps with fresh inputs.
    for (auto& x : h_state) x = uniform(-2.0F, 2.0F);
    CHECK(hipMemcpy(states[0], h_state.data(), state_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(states[1], h_state.data(), state_n * sizeof(float), hipMemcpyHostToDevice));
    bool state_equal = true, core_equal = true;
    std::vector<float> ra(state_n), rb(state_n), ca(core_n), cb(core_n);
    for (int step = 0; step < 8; ++step) {
        for (auto& x : h_qkv) x = uniform(-1.0F, 1.0F);
        for (auto& x : h_beta) x = uniform(0.0F, 1.0F);
        for (auto& x : h_gate) x = uniform(-0.5F, 0.0F);
        CHECK(hipMemcpy(qkv, h_qkv.data(), qkv_n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(beta, h_beta.data(), value_heads * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(gate, h_gate.data(), value_heads * sizeof(float), hipMemcpyHostToDevice));
        launch(false, grid, qkv, beta, gate, states[0], core_a, key_heads, value_heads);
        launch(true, grid, qkv, beta, gate, states[1], core_b, key_heads, value_heads);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(ra.data(), states[0], state_n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(rb.data(), states[1], state_n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(ca.data(), core_a, core_n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(cb.data(), core_b, core_n * sizeof(float), hipMemcpyDeviceToHost));
        state_equal = state_equal && std::memcmp(ra.data(), rb.data(), state_n * sizeof(float)) == 0;
        core_equal = core_equal && std::memcmp(ca.data(), cb.data(), core_n * sizeof(float)) == 0;
    }
    std::printf("gdn-step-bench identity value_heads=%u key_heads=%u steps=8 state_bits=%s core_bits=%s\n", value_heads,
                key_heads, state_equal ? "EQUAL" : "DIFFER", core_equal ? "EQUAL" : "DIFFER");

    // Timing: per round, `iters` sweeps over `layers` states for each arm (ABAB order alternates per round).
    for (std::uint32_t l = 0; l < layers; ++l)
        CHECK(hipMemcpy(states[l + 1U], h_state.data(), state_n * sizeof(float), hipMemcpyHostToDevice));
    hipEvent_t start, stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    auto time_arm = [&](bool wave) {
        CHECK(hipEventRecord(start));
        for (int it = 0; it < iters; ++it)
            for (std::uint32_t l = 0; l < layers; ++l)
                launch(wave, grid, qkv, beta, gate, states[l + 1U], core_a, key_heads, value_heads);
        CHECK(hipEventRecord(stop));
        CHECK(hipEventSynchronize(stop));
        float ms = 0.0F;
        CHECK(hipEventElapsedTime(&ms, start, stop));
        return 1000.0 * static_cast<double>(ms) / (static_cast<double>(iters) * layers);
    };
    time_arm(false);  // warm-up, discarded
    time_arm(true);
    std::vector<double> block_us, wave_us;
    for (int r = 0; r < rounds; ++r) {
        const bool wave_first = (r % 2) == 1;
        const double first = time_arm(wave_first);
        const double second = time_arm(!wave_first);
        (wave_first ? wave_us : block_us).push_back(first);
        (wave_first ? block_us : wave_us).push_back(second);
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double b = median(block_us), w = median(wave_us);
    const double bytes = 2.0 * static_cast<double>(state_n) * sizeof(float);
    std::printf("gdn-step-bench timing layers=%u rounds=%d iters=%d block_us=%.2f wave_us=%.2f wave/block=%.3f "
                "block_GBps=%.1f wave_GBps=%.1f\n",
                layers, rounds, iters, b, w, w / b, bytes / (b * 1.0e3), bytes / (w * 1.0e3));
    std::printf("gdn-step-bench rounds block_us=");
    for (double x : block_us) std::printf("%.2f,", x);
    std::printf(" wave_us=");
    for (double x : wave_us) std::printf("%.2f,", x);
    std::printf("\n");
    return (state_equal && core_equal) ? 0 : 1;
}
