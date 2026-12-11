// Host checks of core/strided_ahead.hpp: the chunked visit order is the plain strided loop's order, the chunked sum
// is bitwise the plain loop's sum, and the shared-gate leaf at hidden 2048 (256 threads) is one chunk per leaf.
#include "core/strided_ahead.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what, std::uint32_t width, std::uint32_t leaf) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s width %u leaf %u\n", what, static_cast<unsigned>(width), static_cast<unsigned>(leaf));
}

template <class G>
std::vector<std::uint32_t> chunked_visits(std::uint32_t width, std::uint32_t leaf) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t first = leaf; first < width; first += G::step)
        for (std::uint32_t k = 0; k < G::count; ++k)
            if (G::valid(first, k, width)) out.push_back(G::feature(first, k));
    return out;
}

std::vector<std::uint32_t> plain_visits(std::uint32_t width, std::uint32_t leaf, std::uint32_t stride) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t feature = leaf; feature < width; feature += stride) out.push_back(feature);
    return out;
}

// The device leaf's two passes (loads, then FMAs in ascending k) against the plain loop. Both use the same
// multiply-add expression, so equal order gives equal bits (contraction is off for this target).
template <class G>
float chunked_sum(const std::vector<float>& a, const std::vector<float>& w, std::uint32_t width, std::uint32_t leaf) {
    float sum = 0.0F;
    for (std::uint32_t first = leaf; first < width; first += G::step) {
        float x[G::count] = {};
        float y[G::count] = {};
        for (std::uint32_t k = 0; k < G::count; ++k) {
            const auto index = G::loaded(first, k, width);
            if (index >= width || (G::valid(first, k, width) && index != G::feature(first, k))) {
                check(false, "loaded index", width, first);
                return 0.0F;
            }
            x[k] = a[index];
            y[k] = w[index];
        }
        for (std::uint32_t k = 0; k < G::count; ++k)
            if (G::valid(first, k, width)) sum += x[k] * y[k];
    }
    return sum;
}

float plain_sum(const std::vector<float>& a, const std::vector<float>& w, std::uint32_t width, std::uint32_t leaf,
    std::uint32_t stride) {
    float sum = 0.0F;
    for (std::uint32_t feature = leaf; feature < width; feature += stride) sum += a[feature] * w[feature];
    return sum;
}

std::uint32_t bits(float value) {
    std::uint32_t out = 0;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

template <class G>
void check_geometry(std::uint32_t max_width) {
    // Deterministic data with wide exponent range, so a reordered sum would change bits.
    std::vector<float> a(max_width), w(max_width);
    std::uint32_t state = 0x9e3779b9U;
    for (std::uint32_t i = 0; i < max_width; ++i) {
        state = state * 1664525U + 1013904223U;
        const float m = static_cast<float>(state >> 8) / 16777216.0F - 0.5F;
        a[i] = m * static_cast<float>(1U << (i % 13U));
        state = state * 1664525U + 1013904223U;
        w[i] = (static_cast<float>(state >> 8) / 16777216.0F - 0.5F) / static_cast<float>(1U << (i % 7U));
    }
    const std::uint32_t widths[] = {1U, 7U, 255U, 256U, 257U, 1000U, 2047U, 2048U, 2049U, 2304U, 2560U, 3072U, 4096U,
        5120U, max_width};
    for (const auto width : widths) {
        for (std::uint32_t leaf = 0; leaf < G::stride + 2U; ++leaf) {
            check(chunked_visits<G>(width, leaf) == plain_visits(width, leaf, G::stride), "visit order", width, leaf);
            check(bits(chunked_sum<G>(a, w, width, leaf)) == bits(plain_sum(a, w, width, leaf, G::stride)), "sum bits",
                width, leaf);
            const auto visits = plain_visits(width, leaf, G::stride).size();
            check(G::chunks(width, leaf) == (visits + G::count - 1U) / G::count, "chunk count", width, leaf);
        }
    }
}
}  // namespace

int main() {
    using SharedGate = strix::core::ahead::StridedChunks<8U, 256U>;
    check_geometry<SharedGate>(6144U);
    check_geometry<strix::core::ahead::StridedChunks<3U, 32U>>(6144U);
    // The shared-gate leaf at hidden 2048: every one of the 256 leaves issues all 8 load pairs in one chunk.
    for (std::uint32_t leaf = 0; leaf < 256U; ++leaf) check(SharedGate::chunks(2048U, leaf) == 1U, "2048 one chunk", 2048U, leaf);
    check(SharedGate::chunks(2048U, 2048U) == 0U, "empty leaf", 2048U, 2048U);
    if (failures) {
        std::fprintf(stderr, "strided ahead: %d failures\n", failures);
        return 1;
    }
    std::printf("strided ahead: chunk order, sum bits and chunk counts match the plain strided loop\n");
    return 0;
}
