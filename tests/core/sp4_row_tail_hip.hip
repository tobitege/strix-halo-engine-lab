// SP4 output projection with its store tail, HIP body (f16_tile_gemm::small_m: Refill policy, sp4_round_tail_kernel,
// core::try_enqueue_resident_sp4_row_tail). No model. Bitwise checks on real SP4 rows (GPTQ-encoded, the engine's
// projection shapes 3072 -> 2304 and a partial last panel 2304 -> 1000):
//   1. Refill::after_mma == Refill::incumbent for the partial-tile kernel and the single-wave kernel (every output);
//   2. the fused launch == gemm_sp4 (incumbent partial tile) + the separate BF16 round + the store tail
//      (moe_core::r1_tail::ConvResidualTail<4>: post convolution, history commit, residual add) launched separately,
//      for the projection row, the convolved / summed row and the history;
//   3. with residual_mix::ReadoutTail: + the readout launch_mix would run next (2 and 5 banks), and with
//      TransitionNormAfter: + launch_transition's layer-input RMS; the block counter returns to zero (3 launches and
//      graph replays);
//   4. negative control: the same comparison against the unrounded projection must differ.
// Prints "sp4 row tail hip: PASS".
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunneeded-internal-declaration"
#include "core/residual_mix.hpp"
#include "core/residual_transition_hip.hpp"
#pragma clang diagnostic pop
#include "core/resident_q8_rows.hpp"
#include "moe_core/r1_tail.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace core = strix::core;
namespace weight = strix::weight;
namespace sp = strix::weight::sp;
namespace small = strix::core::f16_tile_gemm::small_m;
namespace mix = strix::core::residual_mix;
using S = sp::SP4Storage;
using Conv = strix::moe_core::r1_tail::ConvResidualTail<4U>;

void check(hipError_t status, const char* what) {
    if (status != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    check(hipMalloc(&device, host.size() * sizeof(T)), "allocate");
    check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return device;
}
template <class T>
std::vector<T> download(const T* device, std::size_t count) {
    std::vector<T> host(count);
    check(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost), "download");
    return host;
}
std::size_t mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return bad;
}
std::uint16_t bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return static_cast<std::uint16_t>(bits >> 16U);
}

struct Matrix {
    std::vector<std::uint8_t> bytes;
    std::int32_t base{};
};
Matrix make_sp4(std::size_t n, std::size_t k, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 0.02F);
    std::vector<float> w(n * k);
    for (auto& v : w) v = dist(rng);
    const auto header = sp::make_header<S>(w.data(), n, k, sp::default_table<4>());
    Matrix m;
    m.bytes.resize(n * S::row_bytes(k));
    weight::lowbit::gptq::Options o;
    if (!weight::lowbit::gptq::encode_rows_sp<S>(header, w.data(), n, k, m.bytes.data(), o))
        throw std::runtime_error("SP4 encode");
    m.base = header.base;
    return m;
}

// The separate launches of the incumbent sequence: the Bf16Round pass (row_transforms::Bf16Round's function) and the
// tail's own per-channel body.
__global__ void round_rows(float* row, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) row[i] = weight::scalar_float::bf16_round(row[i]);
}
__global__ void apply_tail(Conv tail, const float* value, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto staged = tail.stage(0U, i);
    tail.finish(staged, 0U, i, value[i]);
}

using RowsKernel = void (*)(const float*, unsigned, unsigned, std::size_t, core::f16_tile_gemm::Q8WeightProjectionGroup<1U>,
                            small::OuterScales<1U>, small::SharedInput);
std::vector<float> launch_rows(RowsKernel kernel, dim3 grid, unsigned threads, const float* x, unsigned k,
                               const core::f16_tile_gemm::Q8WeightProjectionGroup<1U>& group, float outer, float* y,
                               unsigned n) {
    check(hipMemset(y, 0xFF, n * sizeof(float)), "poison");
    kernel<<<grid, threads>>>(x, 1U, k, static_cast<std::size_t>(S::row_bytes(k)), group,
                              small::OuterScales<1U>{{outer}}, small::SharedInput{});
    check(hipGetLastError(), "launch");
    check(hipDeviceSynchronize(), "sync");
    return download(y, n);
}

// 1. Refill policy: same bits.
bool check_refill(unsigned n, unsigned k, std::mt19937& rng) {
    const auto m = make_sp4(n, k, rng);
    std::uniform_real_distribution<float> act(-3.0F, 3.0F);
    std::vector<float> x(k);
    for (auto& v : x) v = act(rng);
    auto* dw = upload(m.bytes);
    auto* dx = upload(x);
    float* dy{};
    check(hipMalloc(&dy, n * sizeof(float)), "allocate");
    core::f16_tile_gemm::Q8WeightProjectionGroup<1U> group{};
    group.append({dw, n, dy});
    const float outer = std::ldexp(1.0F, m.base);
    const dim3 panels(group.first_panel[1]), waves(group.first_panel[1] * small::kSp4WavesPerPanel);
    const auto a = launch_rows(small::sp4_kernel<1U, 1U, true, small::SharedInput>, panels, 128U, dx, k, group, outer, dy, n);
    const auto b = launch_rows(small::sp4_kernel<1U, 1U, true, small::SharedInput, small::Refill::after_mma>, panels, 128U,
                               dx, k, group, outer, dy, n);
    const auto c = launch_rows(small::sp4_single_wave_kernel<1U, small::SharedInput>, waves, 32U, dx, k, group, outer, dy, n);
    const auto d = launch_rows(small::sp4_single_wave_kernel<1U, small::SharedInput, small::Refill::after_mma>, waves, 32U,
                               dx, k, group, outer, dy, n);
    const auto bad = mismatches(a, b) + mismatches(a, c) + mismatches(a, d);
    std::printf("sp4 row tail hip refill n%u k%u: %s (mismatches %zu)\n", n, k, bad == 0U ? "ok" : "FAIL", bad);
    for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), static_cast<void*>(dy)}) (void)hipFree(p);
    return bad == 0U;
}

struct TailCase {
    const char* name;
    unsigned n, k;
    unsigned banks;  // 0: no readout; else previous banks + the current one
    bool norm;
    unsigned replays;  // 0: three plain launches; n: n graph replays of one captured launch
};

bool check_tail(const TailCase& test, std::mt19937& rng) {
    const unsigned n = test.n, k = test.k;
    const auto m = make_sp4(n, k, rng);
    std::uniform_real_distribution<float> act(-3.0F, 3.0F), value(-1.0F, 1.0F);
    std::vector<float> x(k), conv_w(4U * n), history(3U * n), residual(n), queries(n);
    for (auto& v : x) v = act(rng);
    for (auto& v : conv_w) v = weight::scalar_float::bf16_round(value(rng) * 0.5F);
    for (auto& v : history) v = weight::scalar_float::bf16_round(value(rng) * 2.0F);
    for (auto& v : residual) v = value(rng) * 4.0F;
    for (auto& v : queries) v = value(rng);
    std::vector<std::vector<float>> previous(test.banks > 1U ? test.banks - 1U : 0U, std::vector<float>(n));
    for (auto& bank : previous)
        for (auto& v : bank) v = value(rng) * 3.0F;
    std::vector<std::uint16_t> gain(n);
    for (auto& g : gain) g = bf16(1.0F + value(rng) * 0.5F);

    auto* dw = upload(m.bytes);
    auto* dx = upload(x);
    auto* dconv = upload(conv_w);
    auto* dres = upload(residual);
    auto* dq = upload(queries);
    auto* dgain = upload(gain);
    std::vector<float*> dprev;
    for (const auto& bank : previous) dprev.push_back(upload(bank));
    // a = incumbent sequence, b = fused launch, c = incumbent without the round (negative control).
    float *hist[3]{}, *proj[3]{}, *sum[3]{}, *read[3]{}, *norm[3]{};
    for (unsigned i = 0; i < 3U; ++i) {
        hist[i] = upload(history);
        for (float** p : {&proj[i], &sum[i], &read[i], &norm[i]}) {
            check(hipMalloc(p, n * sizeof(float)), "allocate");
            check(hipMemset(*p, 0xFF, n * sizeof(float)), "poison");
        }
    }
    unsigned* counter{};
    check(hipMalloc(&counter, sizeof(unsigned)), "allocate");
    check(hipMemset(counter, 0, sizeof(unsigned)), "zero");
    const core::ShortConvolution plan{n, 4U, 0U, 1.0F, 4.0F};
    const auto conv = [&](unsigned i) { return Conv{plan, dconv, hist[i], nullptr, dres, sum[i], true, false}; };
    const auto bind = [&](unsigned i) {
        mix::MixArgs args{};
        std::vector<mix::ConstRows> spans;
        for (auto* bank : dprev) spans.emplace_back(bank, n);
        const std::array outputs{mix::MutableRows(read[i], n)};
        if (!mix::bind_residual_read(args, spans, mix::ConstRows(sum[i], n), mix::ConstRows(dq, n), outputs, n, 1U,
                                     1e-6F))
            throw std::runtime_error("bind_residual_read");
        return args;
    };
    const auto x_projection = [&](float* output) {
        core::f16_tile_gemm::Q8WeightProjectionGroup<1U> group{};
        group.append({dw, n, output});
        return group;
    };
    const float outer = std::ldexp(1.0F, m.base);
    const unsigned blocks = (n + 255U) / 256U;
    // Incumbent: partial-tile SP4 launch, round, tail, readout (or transition).
    for (unsigned i : {0U, 2U}) {
        check(small::gemm_sp4(dx, 1U, k, x_projection(proj[i]), small::OuterScales<1U>{{outer}}, nullptr), "gemm_sp4");
        if (i == 0U) round_rows<<<blocks, 256>>>(proj[i], n);
        apply_tail<<<blocks, 256>>>(conv(i), proj[i], n);
        check(hipGetLastError(), "incumbent tail");
        if (test.banks != 0U) {
            const auto args = bind(i);
            check(test.norm ? mix::launch_transition(mix::TransitionArgs{args, {}, {{dgain, norm[i]}}, 1e-5F}, nullptr)
                            : mix::launch_mix(args, nullptr), "incumbent readout");
        }
    }
    check(hipDeviceSynchronize(), "incumbent sync");
    // Fused: one launch (three plain launches or graph replays: each reads the same history it then commits, so
    // the history is restored before each launch).
    weight::ResidentMatrixView matrix{{dw, m.bytes.size()}, weight::kSP4TWeightStorage, n, k, S::row_bytes(k)};
    matrix.outer_exponent = m.base;
    const core::ResidentRowProjection bound{matrix, n, proj[1]};
    const auto run_fused = [&](hipStream_t stream, const auto& tail) {
        const auto launched = core::try_enqueue_resident_sp4_row_tail(dx, k, bound, tail, stream,
                                                                      core::LowBitArithmetic::f16_group_scale);
        if (!launched) throw std::runtime_error("SP4 row tail not admitted");
        check(*launched, "fused launch");
    };
    const auto launches = [&](const auto& tail) {
        if (test.replays == 0U) {
            for (unsigned r = 0; r < 3U; ++r) {
                check(hipMemcpy(hist[1], history.data(), history.size() * sizeof(float), hipMemcpyHostToDevice), "reset");
                run_fused(nullptr, tail);
            }
            check(hipDeviceSynchronize(), "fused sync");
            return;
        }
        hipStream_t stream{};
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        check(hipStreamCreate(&stream), "stream");
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture");
        run_fused(stream, tail);
        check(hipStreamEndCapture(stream, &graph), "end capture");
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        for (unsigned r = 0; r < test.replays; ++r) {
            check(hipMemcpyAsync(hist[1], history.data(), history.size() * sizeof(float), hipMemcpyHostToDevice, stream),
                  "reset");
            check(hipGraphLaunch(exec, stream), "replay");
        }
        check(hipStreamSynchronize(stream), "replay sync");
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
        (void)hipStreamDestroy(stream);
    };
    if (test.banks == 0U) {
        launches(conv(1));
    } else {
        const auto args = bind(1);
        const mix::TransitionNormAfter after{{dgain, norm[1]}, 1e-5F};
        if (!mix::tail_readout_admits(args) || (test.norm && !mix::tail_readout_norm_admits(args, after.norm)))
            throw std::runtime_error("readout not admitted");
        launches(mix::ReadoutTail<Conv, mix::TransitionNormAfter>{conv(1), args, counter,
                                                                  test.norm ? after : mix::TransitionNormAfter{}});
    }
    const auto get = [&](float* const (&rows)[3], unsigned i, std::size_t count) { return download(rows[i], count); };
    std::size_t bad = mismatches(get(proj, 0, n), get(proj, 1, n)) + mismatches(get(sum, 0, n), get(sum, 1, n)) +
                      mismatches(get(hist, 0, 3U * n), get(hist, 1, 3U * n));
    if (test.banks != 0U) bad += mismatches(get(read, 0, n), get(read, 1, n));
    if (test.norm) bad += mismatches(get(norm, 0, n), get(norm, 1, n));
    // Negative control: the fused bits are not the unrounded sequence's.
    const std::size_t control = mismatches(get(proj, 2, n), get(proj, 1, n)) + mismatches(get(sum, 2, n), get(sum, 1, n));
    const auto count = download(counter, 1U).front();
    const bool pass = bad == 0U && control != 0U && count == 0U;
    std::printf("sp4 row tail hip %s: %s (mismatches %zu, unrounded control differs %zu, counter %u)\n", test.name,
                pass ? "ok" : "FAIL", bad, control, count);
    for (unsigned i = 0; i < 3U; ++i)
        for (float* p : {hist[i], proj[i], sum[i], read[i], norm[i]}) (void)hipFree(p);
    for (float* p : {dx, dconv, dres, dq}) (void)hipFree(p);
    for (float* p : dprev) (void)hipFree(p);
    (void)hipFree(dw);
    (void)hipFree(dgain);
    (void)hipFree(counter);
    return pass;
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(20261206U);
        bool pass = check_refill(2304U, 3072U, rng) && check_refill(1000U, 2304U, rng) &&
                    check_refill(8192U, 2304U, rng);
        const TailCase cases[] = {
            {"conv-add w2304", 2304U, 3072U, 0U, false, 0U},
            {"conv-add w1000", 1000U, 2304U, 0U, false, 0U},
            {"readout b2", 2304U, 3072U, 2U, false, 0U},
            {"readout b5", 2304U, 3072U, 5U, false, 0U},
            {"readout+norm b3", 2304U, 3072U, 3U, true, 0U},
            {"readout+norm b3 graph x4", 2304U, 3072U, 3U, true, 4U},
        };
        for (const auto& test : cases) pass = check_tail(test, rng) && pass;
        std::printf("sp4 row tail hip: %s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("sp4 row tail hip: FAIL (%s)\n", error.what());
        return 1;
    }
}
