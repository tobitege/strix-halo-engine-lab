// TURBO prefill attention port (attn_core/bf16_relative_bias_prefill.hpp) vs the incumbent prefill flash
// (dense::append_prepared_bf16, Inkling prefill policy) on the same operands: the port is lossy (BF16 Q and P), so the
// check is a bound, plus failure word 0 and identical KV caches; and chunk invariance (bits). Exit 77 without a device.
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/bf16_relative_bias_prefill.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace dense = strix::attn_core::dense;
namespace tp = strix::attn_core::turbo_prefill;

namespace {

constexpr unsigned kDim = 128U, kGroup = 3U, kKvHeads = 2U, kHeads = kKvHeads * kGroup, kExtent = 1024U;

struct Policy : dense::PreparedBf16Policy<kDim, kGroup, true, true, 1U, 64U> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};

#define CHECK_HIP(x)                                                                        \
    do {                                                                                    \
        const hipError_t e_ = (x);                                                          \
        if (e_ != hipSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    if (hipMalloc(&d, h.size() * sizeof(T)) != hipSuccess) return nullptr;
    if (hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) return nullptr;
    return d;
}

int run_case(unsigned first, unsigned rows, unsigned window, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const unsigned slots = first + rows;
    std::vector<float> q(std::size_t{rows} * kHeads * kDim), k(std::size_t{rows} * kKvHeads * kDim), v(k.size()),
        bias(std::size_t{rows} * kHeads * kExtent), sinks(std::size_t{rows} * kHeads);
    for (auto& x : q) x = n(rng);
    for (auto& x : k) x = n(rng);
    for (auto& x : v) x = n(rng);
    for (auto& x : bias) x = 0.5F * n(rng);
    for (auto& x : sinks) x = n(rng);
    std::vector<std::uint16_t> prefix(std::size_t{slots} * kKvHeads * kDim, 0U);
    for (std::size_t i = 0; i < std::size_t{first} * kKvHeads * kDim; ++i) {
        float x = n(rng);
        std::uint32_t u;
        __builtin_memcpy(&u, &x, 4);
        prefix[i] = static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
    }
    std::vector<std::uint16_t> zero(kDim, 0U);
    float *dq = upload(q), *dk = upload(k), *dv = upload(v), *db = upload(bias), *ds = upload(sinks);
    std::uint16_t *ck[2] = {upload(prefix), upload(prefix)}, *cv[2] = {upload(prefix), upload(prefix)}, *dz = upload(zero);
    float* out[2] = {};
    unsigned* fail[2] = {};
    for (int i = 0; i < 2; ++i) {
        CHECK_HIP(hipMalloc(&out[i], q.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&fail[i], sizeof(unsigned)));
        CHECK_HIP(hipMemset(fail[i], 0, sizeof(unsigned)));
    }
    for (int i = 0; i < 2; ++i) {
        const strix::attn_core::PreparedGqaAttentionRows r{dq, dk, dv, db, ds, out[i], first, rows};
        const dense::PreparedBf16Cache cache{ck[i], cv[i], dz, slots, false};
        const hipError_t st = i == 0
            ? dense::append_prepared_bf16<Policy>(kKvHeads, window, kExtent, r, cache, fail[i], nullptr, {}, 1U)
            : tp::append_turbo_prefill<Policy>(kKvHeads, window, kExtent, r, cache, fail[i], nullptr);
        CHECK_HIP(st);
    }
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> a(q.size()), b(q.size());
    std::vector<std::uint16_t> ka(prefix.size()), kb(prefix.size());
    unsigned fa = 0, fb = 0;
    CHECK_HIP(hipMemcpy(a.data(), out[0], a.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(b.data(), out[1], b.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ka.data(), ck[0], ka.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(kb.data(), ck[1], kb.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&fa, fail[0], 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&fb, fail[1], 4, hipMemcpyDeviceToHost));
    bool grouped_equal = true;
    if (strix::hip::arch::target_from_name(strix::hip::arch::detail::current_device_caps().arch) ==
        strix::hip::arch::Target::Gfx1151) {
        std::vector<float> grouped(q.size());
        CHECK_HIP(hipMemset(fail[0], 0, sizeof(unsigned)));
        const tp::Args args{dq, out[0], db, ds, fail[0], rows, kHeads, kExtent, first, window, Policy::kScaleLog2};
        const dim3 grid(kKvHeads, (rows + tp::kBlockQ - 1U) / tp::kBlockQ);
        tp::bf16_relative_bias_prefill_kernel<kDim, kGroup, tp::SlotKv, kGroup>
            <<<grid, tp::kThreads * kGroup>>>(args, tp::SlotKv{ck[1], cv[1], kKvHeads, slots, false});
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipMemcpy(grouped.data(), out[0], grouped.size() * sizeof(float), hipMemcpyDeviceToHost));
        unsigned grouped_flag = 0;
        CHECK_HIP(hipMemcpy(&grouped_flag, fail[0], sizeof(grouped_flag), hipMemcpyDeviceToHost));
        grouped_equal = grouped_flag == 0U && std::memcmp(grouped.data(), b.data(), b.size() * sizeof(float)) == 0;
        std::printf("TURBO_PREFILL grouped/per-head bytes: %s\n", grouped_equal ? "equal" : "DIFF");
    }
    double worst = 0.0, sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(double(a[i]) - b[i]);
        worst = std::fmax(worst, std::isfinite(d) ? d : 1e30);
        sum += d;
    }
    const bool ok = fa == 0U && fb == 0U && ka == kb && worst < 3e-2 && grouped_equal;
    std::printf("TURBO_PREFILL first=%u rows=%u window=%u: max|turbo-incumbent|=%.3g mean=%.3g fail=%u/%u kv=%s %s\n",
                first, rows, window, worst, sum / double(a.size()), fa, fb, ka == kb ? "same" : "DIFF",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Chunk invariance: the served cohort sends every prompt row to this route whatever the height of its window
// (inkling2 MiniTurboPrefillRows::prompt), and the scheduler picks the chunking, so a row's bits must not depend on
// it. One call over all rows against the same rows appended in chunks (including 1..16-row remainders): equal bits.
int run_chunks(unsigned first, unsigned rows, unsigned window, unsigned seed, std::vector<unsigned> cuts) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const unsigned slots = first + rows;
    std::vector<float> q(std::size_t{rows} * kHeads * kDim), k(std::size_t{rows} * kKvHeads * kDim), v(k.size()),
        bias(std::size_t{rows} * kHeads * kExtent), sinks(std::size_t{rows} * kHeads);
    for (auto& x : q) x = n(rng);
    for (auto& x : k) x = n(rng);
    for (auto& x : v) x = n(rng);
    for (auto& x : bias) x = 0.5F * n(rng);
    for (auto& x : sinks) x = n(rng);
    std::vector<std::uint16_t> prefix(std::size_t{slots} * kKvHeads * kDim, 0U);
    for (std::size_t i = 0; i < std::size_t{first} * kKvHeads * kDim; ++i) prefix[i] = static_cast<std::uint16_t>(0x3C00U + ((i * 2654435761U >> 22U) & 0x3FFU));
    std::vector<std::uint16_t> zero(kDim, 0U);
    float *dq = upload(q), *dk = upload(k), *dv = upload(v), *db = upload(bias), *ds = upload(sinks);
    std::uint16_t *ck[2] = {upload(prefix), upload(prefix)}, *cv[2] = {upload(prefix), upload(prefix)}, *dz = upload(zero);
    float* out[2] = {};
    unsigned* fail[2] = {};
    for (int i = 0; i < 2; ++i) {
        CHECK_HIP(hipMalloc(&out[i], q.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&fail[i], sizeof(unsigned)));
        CHECK_HIP(hipMemset(fail[i], 0, sizeof(unsigned)));
    }
    const std::size_t qrow = std::size_t{kHeads} * kDim, krow = std::size_t{kKvHeads} * kDim, brow = std::size_t{kHeads} * kExtent;
    {
        const strix::attn_core::PreparedGqaAttentionRows r{dq, dk, dv, db, ds, out[0], first, rows};
        CHECK_HIP(tp::append_turbo_prefill<Policy>(kKvHeads, window, kExtent, r, {ck[0], cv[0], dz, slots, false},
                                                   fail[0], nullptr));
    }
    cuts.push_back(rows);
    unsigned begin = 0U;
    for (const unsigned end : cuts) {
        const strix::attn_core::PreparedGqaAttentionRows r{dq + begin * qrow, dk + begin * krow, dv + begin * krow,
            db + begin * brow, ds + std::size_t{begin} * kHeads, out[1] + begin * qrow, first + begin, end - begin};
        CHECK_HIP(tp::append_turbo_prefill<Policy>(kKvHeads, window, kExtent, r, {ck[1], cv[1], dz, slots, false},
                                                   fail[1], nullptr));
        begin = end;
    }
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> a(q.size()), b(q.size());
    unsigned fa = 0, fb = 0;
    CHECK_HIP(hipMemcpy(a.data(), out[0], a.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(b.data(), out[1], b.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&fa, fail[0], 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&fb, fail[1], 4, hipMemcpyDeviceToHost));
    const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    const bool ok = fa == 0U && fb == 0U && same;
    std::printf("TURBO_PREFILL_CHUNKS first=%u rows=%u window=%u pieces=%zu: bits %s fail=%u/%u %s\n", first, rows,
                window, cuts.size(), same ? "equal" : "DIFF", fa, fb, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    int rc = 0;
    rc |= run_case(0U, 200U, 0U, 1U);
    rc |= run_case(1500U, 257U, 0U, 2U);
    rc |= run_case(1500U, 130U, 1024U, 3U);
    rc |= run_case(37U, 65U, 0U, 4U);
    rc |= run_chunks(0U, 200U, 0U, 5U, {1U, 17U, 33U, 97U, 113U, 177U});
    rc |= run_chunks(1500U, 257U, 0U, 6U, {16U, 80U, 81U, 145U, 241U});
    rc |= run_chunks(1500U, 130U, 1024U, 7U, {5U, 64U, 70U, 128U});
    return rc;
}
