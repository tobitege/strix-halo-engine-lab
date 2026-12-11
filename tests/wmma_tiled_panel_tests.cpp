#include "core/wmma_tiled_panel_plan.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace strix::core::wmma_panel;

void check(bool good, const char* message) {
    if (!good) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(1);
    }
}

template<WeightClass Weight>
void check_selection() {
    constexpr auto legacy = Width::legacy, small = Width::rows64, wide = Width::rows128;
    constexpr Resources small_ok{Tile<Weight, small>::lds_bytes, 60, 0, 4};
    constexpr Resources wide_ok{Tile<Weight, wide>::lds_bytes, 64, 0, 4};
    const auto select = [&](Resources small_resources, Resources wide_resources,
                            unsigned outputs = 256, unsigned inputs = 384, unsigned rows = 65, Width request = Width::rows128) {
        return select_panel<Weight>(request, outputs, inputs, rows, small_resources, wide_resources);
    };

    check(select(small_ok, wide_ok) == wide, "resident 128-row panel");
    check(select(small_ok, wide_ok, 192) == small, "128-row output tail falls back");
    check(select(small_ok, wide_ok, 33) == legacy, "unsupported output stride geometry");
    check(select(small_ok, wide_ok, 256, 320) == legacy, "incomplete BK128");
    check(select(small_ok, wide_ok, 256, 384, 7) == legacy, "small row batch");
    check(select(small_ok, wide_ok, 256, 384, 65, small) == small, "64-row upper limit");
    check(select(small_ok, wide_ok, 256, 384, 65, legacy) == legacy, "switch off");
    check(select(small_ok, {}) == small, "missing resource evidence");
    check(select(small_ok, {kMaxLds + 1U, 64, 0, 4}) == small, "LDS budget");
    check(select(small_ok, {kMaxLds, 65, 0, 4}) == small, "VGPR budget");
    check(select(small_ok, {kMaxLds, 64, 4, 4}) == small, "private scratch");
    check(select(small_ok, {kMaxLds, 64, 0, 1}) == small, "single resident CTA");
    auto resident_small = small_ok;
    auto limited_wide = wide_ok;
    resident_small.resident_blocks = 8;
    limited_wide.resident_blocks = 2;
    check(select(resident_small, limited_wide) == small, "128-row residency regression");
    check(select({}, {}) == legacy, "no admitted panel");
}

// Scalar FMA transcript, using values representable in FP16. The CPU test
// checks traversal and reduction order; device WMMA rounding is tested
// separately against the pre-existing device implementation.
constexpr unsigned k = 384, n = 256, m = 67;
constexpr std::array<float, 8> samples{65504.0F, 1.0F, -65504.0F, -1.0F,
                                        -0.0F, 0.00006103515625F, 0.25F, -0.125F};
float activation(unsigned row, unsigned i) { return samples[(row * 5U + i * 11U + i / 13U) % samples.size()]; }
float weight(unsigned output, unsigned i) { return samples[(output * 3U + i * 7U + i / 17U) % samples.size()]; }

std::vector<float> reference() {
    std::vector<float> result(m * n);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < n; ++c) {
            float acc = 0.0F;
            for (unsigned i = 0; i < k; ++i) acc = std::fma(activation(r, i), weight(c, i), acc);
            result[r * n + c] = acc;
        }
    return result;
}

template<WeightClass Weight, Width W>
void check_order(const std::vector<float>& expected) {
    using Plan = Tile<Weight, W>;
    std::vector<float> result(m * n, 0.0F);
    for (unsigned start = 0; start < n; start += Plan::outputs)
        for (unsigned first = 0; first < m; first += Plan::rows)
            for (unsigned base = 0; base < k; base += kPanelK)
                for (unsigned stage = 0; stage < kPanelK; stage += Plan::staged_k)
                    for (unsigned u = 0; u < Plan::staged_k; u += kFragmentK)
                        for (unsigned rr = 0; rr < Plan::rows && first + rr < m; ++rr)
                            for (unsigned c = start; c < start + Plan::outputs; ++c) {
                                // A nonidentity CSR-style scatter includes a partial last row batch.
                                const unsigned r = Plan::dense ? first + rr : (first + rr) * 11U % m;
                                float& acc = result[r * n + c];
                                for (unsigned j = 0; j < kFragmentK; ++j) {
                                    const unsigned i = base + stage + u + j;
                                    acc = std::fma(activation(r, i), weight(c, i), acc);
                                }
                            }
    for (std::size_t i = 0; i < result.size(); ++i)
        check(std::bit_cast<std::uint32_t>(result[i]) == std::bit_cast<std::uint32_t>(expected[i]), "per-output FMA order");
}

template<WeightClass Weight>
void check_class(const std::vector<float>& expected) {
    check_selection<Weight>();
    check_order<Weight, Width::rows64>(expected);
    check_order<Weight, Width::rows128>(expected);
}
}  // namespace

int main() {
    const auto expected = reference();
    check_class<WeightClass::dense_q8>(expected);
    check_class<WeightClass::gate_up_q4k>(expected);
    check_class<WeightClass::down_q4k>(expected);
    check_class<WeightClass::down_q6k>(expected);
    std::puts("PASS wmma panel selection and scalar FMA order (4 weight classes)");
}
