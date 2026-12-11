// Host bench of strix/weight/host_rot_lut_calib.hpp: verified_inverse_factor and quantise<Bits> on a deterministic
// synthetic n x K block (Gaussian weights; low-rank plus noise inputs in the rotated basis). Prints one JSON line.
//   rot_lut_calib_bench n k threads repeats [bits = 4]
// Build with -DSTRIX_ROT_LUT_CALIB_SCALAR for the plain loops; -DROT_LUT_CALIB_BENCH_ORIGINAL labels a run against a
// header without kernel_variant(). The image hash must not depend on either, on the CPU, or on the thread count.
#include "core/iu4_gptq.hpp"
#include "core/iu4r.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace calib = strix::weight::rot_lut::calib;

struct Fnv {
    std::uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    }
};

std::vector<float> inputs(std::size_t rows, std::size_t k, std::mt19937& rng) {
    constexpr std::size_t kRank = 24;
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> mix(kRank * k), x(rows * k);
    for (auto& v : mix) v = nd(rng);
    for (std::size_t r = 0; r < rows; ++r) {
        float z[kRank];
        for (auto& v : z) v = nd(rng);
        for (std::size_t j = 0; j < k; ++j) {
            float v = 0.3F * nd(rng);
            for (std::size_t c = 0; c < kRank; ++c) v += z[c] * mix[c * k + j] * (c < 4U ? 2.0F : 0.5F);
            x[r * k + j] = v;
        }
    }
    strix::core::iu4r::rotate_rows(x.data(), rows, k);
    return x;
}

double seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

template <unsigned Bits>
int run(std::size_t n, std::size_t k, unsigned threads, unsigned repeats) {
    std::mt19937 rng(12345U);
    std::normal_distribution<float> nd(0.0F, 0.02F);
    std::vector<float> w(n * k);
    for (auto& v : w) v = nd(rng);
    const std::size_t rows = std::max<std::size_t>(2U * k, 1024U);
    const auto x = inputs(rows, k, rng);
    std::vector<double> h;
    strix::core::gptq::accumulate_hessian(x.data(), rows, k, h);
    const auto header = calib::fit_table<Bits>(w.data(), n, k);

    double best_factor = 1e300, best_code = 1e300;
    calib::Factor factor;
    for (unsigned r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        factor = calib::verified_inverse_factor(h, k, calib::kDefaultDamp, threads);
        best_factor = std::min(best_factor, seconds(t0, std::chrono::steady_clock::now()));
    }
    rl::Image<Bits> image;
    for (unsigned r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        image = calib::quantise<Bits>(w.data(), n, k, header, &factor, nullptr, calib::Options{}, threads);
        best_code = std::min(best_code, seconds(t0, std::chrono::steady_clock::now()));
    }
    Fnv image_hash, factor_hash;
    image_hash.bytes(image.tiles.data(), image.tiles.size());
    for (const float s : image.row_scale) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &s, sizeof bits);
        image_hash.bytes(&bits, sizeof bits);
    }
    factor_hash.bytes(factor.u.data(), factor.u.size() * sizeof(double));

#if defined(ROT_LUT_CALIB_BENCH_ORIGINAL)
    const char* variant = "original";
#else
    const char* variant = calib::kernel_variant();
#endif
    const char* isa = "n/a";
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
    isa = __builtin_cpu_supports("avx512f") ? "avx512f" : __builtin_cpu_supports("avx2") ? "avx2" : "baseline";
#endif
    std::printf(
        "{\"bench\":\"rot_lut_calib\",\"bits\":%u,\"n\":%zu,\"k\":%zu,\"threads\":%u,\"repeats\":%u,\"factor_s\":%.4f,"
        "\"code_s\":%.4f,\"rows_per_s\":%.2f,\"image_fnv64\":\"%016llx\",\"factor_fnv64\":\"%016llx\",\"identity_error\":%.3g,"
        "\"variant\":\"%s\",\"cpu_best_isa\":\"%s\",\"compiler\":\"%s\"}\n",
        Bits, n, k, threads, repeats, best_factor, best_code, static_cast<double>(n) / best_code,
        static_cast<unsigned long long>(image_hash.h), static_cast<unsigned long long>(factor_hash.h), factor.identity_error,
        variant, isa, __VERSION__);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s n k threads repeats [bits = 4]\n", argv[0]);
        return 2;
    }
    const auto n = static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10));
    const auto k = static_cast<std::size_t>(std::strtoull(argv[2], nullptr, 10));
    const auto threads = static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10));
    const auto repeats = static_cast<unsigned>(std::max(1UL, std::strtoul(argv[4], nullptr, 10)));
    const unsigned bits = argc > 5 ? static_cast<unsigned>(std::strtoul(argv[5], nullptr, 10)) : 4U;
    if (n == 0U || k == 0U || k % 256U != 0U || threads == 0U || (bits != 4U && bits != 6U)) {
        std::fprintf(stderr, "n > 0, K a multiple of 256, threads > 0, bits 4 or 6\n");
        return 2;
    }
    try {
        return bits == 4U ? run<4>(n, k, threads, repeats) : run<6>(n, k, threads, repeats);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
