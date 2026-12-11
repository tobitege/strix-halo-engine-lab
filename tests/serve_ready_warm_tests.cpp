// Host tests of the shared ready-time warm prompt rule (strix/serve/ready_warm.hpp).
#include "strix/serve/ready_warm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
using strix::serve::ReadyWarmShape;
using strix::serve::ready_warm_plan;
using strix::serve::kReadyWarmUnset;

// The DeepSeek pair FAST shape of the receipt: band 4,096..32,768, capacity 32,768, context 36,864, cover 8,192, short 64.
constexpr ReadyWarmShape kPair{4096U, 32768U, 32768U, 36864U, 8192U, 64U, 9U};

void test_band_route_at_cover() {
    const auto p = ready_warm_plan(kPair);
    expect(p.rows == 8192U && p.band && std::strcmp(p.reason, "band") == 0, "the dummy prompt is the cover inside the band");
    static_assert(ready_warm_plan(kPair).rows == 8192U, "constexpr rule");
}
void test_bounds() {
    ReadyWarmShape s = kPair;
    s.capacity = 6000U;  // the cover does not fit: the largest in-band prompt the capacity holds, on the 8-row grid
    auto p = ready_warm_plan(s);
    expect(p.rows == 6000U && p.band, "bounded by capacity");
    s.capacity = 6004U;
    p = ready_warm_plan(s);
    expect(p.rows == 6000U && p.band, "8-row grid");
    s = kPair;
    s.cover = 0U;  // no cover: the band's lower edge (the route's first-use work)
    p = ready_warm_plan(s);
    expect(p.rows == 4096U && p.band, "band lower edge without a cover");
    s.cover = 1000000U;
    p = ready_warm_plan(s);
    expect(p.rows == 32768U && p.band, "bounded by the band and capacity");
    s = kPair;
    s.band_min = 4100U;
    s.cover = 4101U;  // grid below the band edge: keep the exact in-band count
    p = ready_warm_plan(s);
    expect(p.rows == 4101U && p.band, "in-band count kept when the grid leaves the band");
}
void test_incumbent() {
    ReadyWarmShape s = kPair;
    s.band_max = 0U;
    auto p = ready_warm_plan(s);
    expect(p.rows == 64U && !p.band && std::strcmp(p.reason, "no-band") == 0, "no band: the short warm prompt");
    s = kPair;
    s.capacity = 2048U;
    p = ready_warm_plan(s);
    expect(p.rows == 64U && !p.band && std::strcmp(p.reason, "band-above-capacity") == 0, "band above capacity");
    p = ready_warm_plan(kPair, 0U);
    expect(p.rows == 64U && !p.band && std::strcmp(p.reason, "off-switch") == 0, "off switch restores the incumbent");
    s = kPair;
    s.capacity = 8U;
    p = ready_warm_plan(s, 0U);
    expect(p.rows == 0U && !p.band, "below the prefill minimum: no prefill warm-up");
}
void test_explicit_and_parse() {
    auto p = ready_warm_plan(kPair, 16384U);
    expect(p.rows == 16384U && p.band && std::strcmp(p.reason, "explicit") == 0, "explicit rows in the band");
    p = ready_warm_plan(kPair, 1000U);
    expect(p.rows == 1000U && !p.band, "explicit rows below the band: short route");
    p = ready_warm_plan(kPair, 100000U);
    expect(p.rows == 32768U, "explicit rows bounded by capacity");
    expect(strix::serve::parse_ready_warm_rows(nullptr) == kReadyWarmUnset, "unset");
    expect(strix::serve::parse_ready_warm_rows("") == kReadyWarmUnset, "empty = unset");
    expect(strix::serve::parse_ready_warm_rows("0") == 0U, "zero");
    expect(strix::serve::parse_ready_warm_rows("8192") == 8192U, "digits");
    bool threw = false;
    try {
        (void)strix::serve::parse_ready_warm_rows("8k");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "a typo is refused");
    threw = false;
    try {
        (void)strix::serve::parse_ready_warm_rows("99999999999");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "too large is refused");
}
}  // namespace

int main() {
    test_band_route_at_cover();
    test_bounds();
    test_incumbent();
    test_explicit_and_parse();
    if (failures != 0) return EXIT_FAILURE;
    std::printf("serve_ready_warm_tests: PASS\n");
    return EXIT_SUCCESS;
}
