// Host check of moe_core/exl3_rot_source.hpp: the decoder equals trellis_codec reference_bits at every position of every
// width, the host twin of the kernel's real-weight block equals the identity of the exact path computed independently in
// double (explicit Hadamard matrix, the forward pass t = H(suh x), y = svh H(D^T t)), and the paired column inverse.
// Build (HIP host pass only): clang++ -x hip --cuda-host-only -std=gnu++20 -I include -I src ...
#include "strix/hip/legacy_intrinsics.hpp"
#include "moe_core/exl3_rot_source.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace tr = strix::core::trellis;
namespace er = strix::moe_core::exl3_rot;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
double had(unsigned i, unsigned j) { return (__builtin_popcount(i & j) & 1) ? -1.0 / std::sqrt(128.0) : 1.0 / std::sqrt(128.0); }
std::uint16_t half_bits(float v) { return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(v)); }
}  // namespace

int main() {
    std::mt19937 rng(7);
    constexpr unsigned in = 256, out = 256;
    // 1 + 2: every width.
    for (unsigned bits = 2; bits <= 8; ++bits) {
        const std::size_t words = std::size_t{in / 16} * (out / 16) * 8U * bits;
        std::vector<std::uint32_t> trellis(words);
        for (auto& w : trellis) w = static_cast<std::uint32_t>(rng());
        std::vector<std::uint16_t> suh(in), svh(out);
        std::uniform_real_distribution<float> u(0.5F, 1.5F);
        for (auto& v : suh) v = half_bits((rng() & 1U) ? u(rng) : -u(rng));
        for (auto& v : svh) v = half_bits((rng() & 1U) ? u(rng) : -u(rng));
        const er::Matrix m{trellis.data(), suh.data(), svh.data(), bits, 0U};
        bool same = true;
        for (unsigned k = 0; k < in; ++k)
            for (unsigned n = 0; n < out; ++n) {
                const std::uint16_t ref = tr::reference_bits(trellis.data(), static_cast<int>(bits), out, k, n);
                const float got = er::decoded(m, out, k, n);
                if (got != tr::half_bits_to_float(ref)) same = false;
            }
        check(same, "decoded() == reference_bits");
        // identity, block (ob, b) = (1, 1)
        const unsigned ob = 1, b = 1;
        static float real[er::kRows][128];
        er::real_block(m, out, ob, b, real);
        // independent: W[n][j] = svh[n] suh[j] sum_{n'} sum_k H[n][n'] D[k][n'] H[k][j]
        double worst = 0.0, scale = 0.0;
        std::vector<double> d(128 * 128);
        for (unsigned k = 0; k < 128; ++k)
            for (unsigned n = 0; n < 128; ++n)
                d[k * 128 + n] = tr::half_bits_to_float(tr::reference_bits(trellis.data(), static_cast<int>(bits), out, b * 128 + k, ob * 128 + n));
        std::vector<double> w(128 * 128);
        for (unsigned n = 0; n < 128; ++n)
            for (unsigned j = 0; j < 128; ++j) {
                double acc = 0.0;
                for (unsigned np = 0; np < 128; ++np)
                    for (unsigned k = 0; k < 128; ++k) acc += had(n, np) * d[k * 128 + np] * had(k, j);
                w[n * 128 + j] = acc * tr::half_bits_to_float(svh[ob * 128 + n]) * tr::half_bits_to_float(suh[b * 128 + j]);
                scale = std::fmax(scale, std::fabs(w[n * 128 + j]));
            }
        for (unsigned n = 0; n < 128; ++n)
            for (unsigned j = 0; j < 128; ++j) worst = std::fmax(worst, std::fabs(real[n][j] - w[n * 128 + j]));
        check(worst <= 2e-5 * scale, "real_block == explicit 2-D identity");
        // forward identity: y[n] of the exact path (one input block, one output block) == sum_j W[n][j] x[j]
        std::vector<double> x(128), t(128, 0.0), acc(128, 0.0);
        for (auto& v : x) v = std::uniform_real_distribution<double>(-1.0, 1.0)(rng);
        for (unsigned i = 0; i < 128; ++i)
            for (unsigned j = 0; j < 128; ++j) t[i] += had(i, j) * x[j] * tr::half_bits_to_float(suh[b * 128 + j]);
        for (unsigned np = 0; np < 128; ++np)
            for (unsigned k = 0; k < 128; ++k) acc[np] += t[k] * d[k * 128 + np];
        double fwd_worst = 0.0, fwd_scale = 0.0;
        for (unsigned n = 0; n < 128; ++n) {
            double y = 0.0, via = 0.0;
            for (unsigned np = 0; np < 128; ++np) y += had(n, np) * acc[np];
            y *= tr::half_bits_to_float(svh[ob * 128 + n]);
            for (unsigned j = 0; j < 128; ++j) via += static_cast<double>(real[n][j]) * x[j];
            fwd_worst = std::fmax(fwd_worst, std::fabs(y - via));
            fwd_scale = std::fmax(fwd_scale, std::fabs(y));
        }
        check(fwd_worst <= 1e-4 * fwd_scale, "sum_j W x == exact-path forward");
        std::printf("bits %u: block max |W| %.4g (err %.3g), forward max |y| %.4g (err %.3g)\n", bits, scale, worst, fwd_scale, fwd_worst);
    }
    // paired column inverse
    for (unsigned inter : {128U, 1024U, 1536U})
        for (unsigned r = 0; r < inter; ++r)
            for (unsigned up = 0; up < 2; ++up) {
                const unsigned col = er::paired_index(r, up);
                check(strix::core::iu4a4_rot::paired_column(col, inter) == r + up * inter, "paired_index inverts paired_column");
            }
    check(er::supported(4096, 1024) && er::supported(6144, 1536) && !er::supported(4096, 1000), "supported");
    std::printf(failures == 0 ? "exl3_rot_source host test: PASS\n" : "exl3_rot_source host test: FAIL\n");
    return failures == 0 ? 0 : 1;
}
