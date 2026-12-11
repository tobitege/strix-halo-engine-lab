// No-model HIP fixture: the one-pass DFlash top-k (row_ops::TopOnePass, one launch) equals the staged path the
// resident drafter runs today (TopChunks 1024 lists -> MergeTop 64 -> fused tail 4 -> 1) bit for bit: ids, value bits,
// tie order and the failure word, for every k in 1..kMaxTopK, vocabs that are not multiples of 1024, heavy ties, -0,
// NaN and +inf. --bench VOCAB ROWS K times both paths (us per call, no model).
#include <hip/hip_runtime.h>

#include "spec/dflash/dflash_rows.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace strix::spec::dflash::row_ops;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

template <class F>
__global__ void each(std::size_t count, F f) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < count) f(i);
}
template <class F>
void run(std::size_t count, F f) {
    each<<<static_cast<unsigned>((count + 255U) / 256U), 256>>>(count, f);
    hip_ok(hipGetLastError(), "staged launch");
}

struct Buffers {
    float *logits = nullptr, *a = nullptr, *b = nullptr, *out = nullptr;
    std::uint32_t *ai = nullptr, *bi = nullptr, *outi = nullptr;
    unsigned* failure = nullptr;
    Buffers(unsigned rows, unsigned vocab) {
        const std::size_t lists = std::size_t{rows} * kTopChunks * kMaxTopK;
        hip_ok(hipMalloc(&logits, std::size_t{rows} * vocab * sizeof(float)), "malloc");
        hip_ok(hipMalloc(&a, lists * sizeof(float)), "malloc");
        hip_ok(hipMalloc(&b, lists * sizeof(float)), "malloc");
        hip_ok(hipMalloc(&ai, lists * sizeof(std::uint32_t)), "malloc");
        hip_ok(hipMalloc(&bi, lists * sizeof(std::uint32_t)), "malloc");
        hip_ok(hipMalloc(&out, std::size_t{rows} * kMaxTopK * sizeof(float)), "malloc");
        hip_ok(hipMalloc(&outi, std::size_t{rows} * kMaxTopK * sizeof(std::uint32_t)), "malloc");
        hip_ok(hipMalloc(&failure, sizeof(unsigned)), "malloc");
    }
    ~Buffers() {
        for (void* p : {static_cast<void*>(logits), static_cast<void*>(a), static_cast<void*>(b), static_cast<void*>(ai),
                        static_cast<void*>(bi), static_cast<void*>(out), static_cast<void*>(outi),
                        static_cast<void*>(failure)})
            static_cast<void>(hipFree(p));
    }
};

// The resident drafter's staged HIP path (fused tail form).
void staged(Buffers& d, unsigned rows, unsigned vocab, unsigned k) {
    run(std::size_t{rows} * kTopChunks, TopChunks{d.logits, vocab, k, d.a, d.ai, d.failure});
    run(std::size_t{rows} * TopMergeTail::inputs,
        MergeTop{d.a, d.ai, kTopChunks, TopMergeTail::fan, k, d.b, d.bi});
    top_merge_tail_kernel<32U><<<rows, 32>>>(TopMergeTail{d.b, d.bi, k, d.out, d.outi});
    hip_ok(hipGetLastError(), "tail launch");
}
void onepass(Buffers& d, unsigned rows, unsigned vocab, unsigned k) {
    hip_ok(launch_top_k_onepass(k, rows, TopOnePass{d.logits, vocab, d.out, d.outi, d.failure}, nullptr), "onepass");
}

struct Result {
    std::vector<float> values;
    std::vector<std::uint32_t> ids;
    unsigned failure = 0U;
};
template <class Path>
Result collect(Buffers& d, unsigned rows, unsigned vocab, unsigned k, Path path) {
    hip_ok(hipMemset(d.failure, 0, sizeof(unsigned)), "memset");
    hip_ok(hipMemset(d.out, 0x5a, std::size_t{rows} * k * sizeof(float)), "memset");
    path(d, rows, vocab, k);
    hip_ok(hipDeviceSynchronize(), "sync");
    Result r;
    r.values.resize(std::size_t{rows} * k);
    r.ids.resize(r.values.size());
    hip_ok(hipMemcpy(r.values.data(), d.out, r.values.size() * sizeof(float), hipMemcpyDeviceToHost), "copy");
    hip_ok(hipMemcpy(r.ids.data(), d.outi, r.ids.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "copy");
    hip_ok(hipMemcpy(&r.failure, d.failure, sizeof(unsigned), hipMemcpyDeviceToHost), "copy");
    return r;
}

void test_equal() {
    unsigned cases = 0U;
    for (const unsigned vocab : {1U, 33U, 1023U, 5003U, 151937U, 262145U}) {
        const unsigned rows = 8U;
        Buffers d(rows, vocab);
        for (const int pattern : {0, 1, 2}) {
            std::mt19937 rng(97U + vocab + static_cast<unsigned>(pattern));
            std::uniform_int_distribution<int> level(-20, 20);
            std::normal_distribution<float> normal(0.0F, 4.0F);
            std::vector<float> logits(std::size_t{rows} * vocab);
            for (auto& x : logits) x = pattern == 1 ? normal(rng) : static_cast<float>(level(rng)) * 0.25F;
            logits[0] = -0.0F;
            if (pattern == 2) {  // non-finite entries: the failure word on both paths
                logits[std::size_t{rows - 1U} * vocab + vocab / 2U] = std::numeric_limits<float>::quiet_NaN();
                if (vocab > 7U) logits[vocab + 7U] = -std::numeric_limits<float>::infinity();
            }
            hip_ok(hipMemcpy(d.logits, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice), "copy");
            for (unsigned k = 1U; k <= kMaxTopK; ++k) {
                const auto s = collect(d, rows, vocab, k, staged);
                const auto o = collect(d, rows, vocab, k, onepass);
                expect(s.ids == o.ids, "one-pass ids == staged ids");
                expect(std::memcmp(s.values.data(), o.values.data(), s.values.size() * sizeof(float)) == 0,
                       "one-pass value bits == staged value bits");
                expect(s.failure == o.failure && o.failure == (pattern == 2 ? 1U : 0U),
                       "one-pass failure word == staged failure word");
                ++cases;
            }
        }
    }
    std::printf("hip_dflash_topk_onepass: equal cases=%u\n", cases);
}

void bench(unsigned vocab, unsigned rows, unsigned k) {
    Buffers d(rows, vocab);
    std::mt19937 rng(5U);
    std::normal_distribution<float> normal(0.0F, 4.0F);
    std::vector<float> logits(std::size_t{rows} * vocab);
    for (auto& x : logits) x = normal(rng);
    hip_ok(hipMemcpy(d.logits, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice), "copy");
    hipEvent_t start, stop;
    hip_ok(hipEventCreate(&start), "event");
    hip_ok(hipEventCreate(&stop), "event");
    const auto time = [&](auto path, const char* name) {
        for (int i = 0; i < 20; ++i) path(d, rows, vocab, k);
        constexpr int iters = 200;
        hip_ok(hipEventRecord(start), "record");
        for (int i = 0; i < iters; ++i) path(d, rows, vocab, k);
        hip_ok(hipEventRecord(stop), "record");
        hip_ok(hipEventSynchronize(stop), "sync");
        float ms = 0.0F;
        hip_ok(hipEventElapsedTime(&ms, start, stop), "elapsed");
        std::printf("hip_dflash_topk_bench path=%s vocab=%u rows=%u k=%u us_per_call=%.2f\n", name, vocab, rows, k,
                    static_cast<double>(ms) * 1000.0 / iters);
    };
    time(staged, "staged");
    time(onepass, "onepass");
    time(staged, "staged");
    time(onepass, "onepass");
    static_cast<void>(hipEventDestroy(start));
    static_cast<void>(hipEventDestroy(stop));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "--bench") == 0) {
        bench(static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)),
              static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10)),
              static_cast<unsigned>(std::strtoul(argv[4], nullptr, 10)));
        return 0;
    }
    test_equal();
    if (failures) {
        std::fprintf(stderr, "hip_dflash_topk_onepass_tests: %d failures\n", failures);
        return 1;
    }
    std::printf("hip_dflash_topk_onepass_tests: PASS\n");
    return 0;
}
