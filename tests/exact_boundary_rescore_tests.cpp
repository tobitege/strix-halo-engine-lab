// Exact top-k through approximate scores (src/core/exact_boundary_rescore.hpp), CPU oracle.
//   1. The contract itself: random exact scores with many ties, random radii, masked items and every k. The set and
//      the ranked result equal a brute-force exact top-k (value descending, index ascending); only band items (set)
//      or band + in items (ranked) reach the exact kernel.
//   2. The uniform-radius case is the 2-delta band of attn_core/index_score_band.hpp.
//   3. Refusals: non-finite and inverted intervals, a non-finite exact value, a violated bound.
//   4. Screened LM head with a coded activation (core/screened_head_coded_activation.hpp): three screens of one
//      head (float activation, A8 with one scale per row, A8 with one scale per 32 elements) stand for a cohort
//      below and above the row count where the cohort form takes over. Every incumbent summation order lies in the
//      interval, and the greedy token, its status and the exact top-k (ids and values) equal the full exact head
//      for every screen: no dependence on the cohort form.
//   5. Sparse block selection through a chained scorer: BF16 operands, the exact scorer sums eight 16-element
//      panels afterwards, the chained scorer carries one running sum. The selected block set equals the exact
//      scorer's top-k and the rescored fraction is reported.
#include "attn_core/index_score_band.hpp"
#include "core/exact_boundary_rescore.hpp"
#include "core/screened_head_coded_activation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

namespace eb = strix::core::exact_boundary;
namespace sh = strix::core::screened_head;
using strix::weight::scalar_float::bf16_encode;
using strix::weight::scalar_float::bf16_round;
using strix::weight::scalar_float::u2f;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0, unsigned b = 0) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::fprintf(stderr, "FAIL: %s (%u, %u)\n", what, a, b);
}

constexpr float kInf = std::numeric_limits<float>::infinity();

// Iterator to row `row` of a row-major matrix.
template <class T>
auto row_at(std::vector<T>& values, std::size_t row, std::size_t width) {
    return values.begin() + static_cast<std::ptrdiff_t>(row * width);
}

// Brute force: every eligible item by the exact order, first k.
std::vector<eb::Selected> brute(std::span<const float> exact, std::span<const eb::Interval> intervals, unsigned k) {
    std::vector<eb::Selected> all;
    for (std::uint32_t i = 0; i < exact.size(); ++i)
        if (!eb::masked(intervals[i])) all.push_back({i, exact[i]});
    std::sort(all.begin(), all.end(), [](const eb::Selected& a, const eb::Selected& b) {
        return eb::ranks_before(a.value, a.index, b.value, b.index);
    });
    if (all.size() > k) all.resize(k);
    return all;
}

std::vector<std::uint32_t> ids_of(std::vector<eb::Selected> items) {
    std::vector<std::uint32_t> ids;
    for (const auto& item : items) ids.push_back(item.index);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool same(const std::vector<eb::Selected>& a, const std::vector<eb::Selected>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].index != b[i].index || std::bit_cast<std::uint32_t>(a[i].value) != std::bit_cast<std::uint32_t>(b[i].value))
            return false;
    return true;
}

// Checks one (intervals, exact, k) case against the brute force; returns the number of items the set path rescored.
unsigned check_case(std::span<const eb::Interval> intervals, std::span<const float> exact, unsigned k, const char* what) {
    const auto want = brute(exact, intervals, k);
    const auto p = eb::plan(intervals, k);
    expect(p.valid(), what, k, 1U);
    if (!p.valid()) return 0U;
    std::vector<unsigned char> asked(exact.size(), 0);
    const auto kernel = [&](std::uint32_t id) {
        asked[id] = 1;
        return exact[id];
    };
    const auto set = eb::select_set(intervals, p, kernel);
    expect(set.valid && set.ids == ids_of(want), what, k, 2U);
    for (std::uint32_t i = 0; i < exact.size(); ++i)
        if (asked[i]) expect(eb::mark(intervals[i], p.cut) == eb::Mark::band, "the set path rescored a band item only", i, k);
    expect(set.rescored == (p.set_decided() ? 0U : p.band.size()), "set rescored count", set.rescored, k);
    std::fill(asked.begin(), asked.end(), static_cast<unsigned char>(0));
    const auto ranked = eb::select_ranked(intervals, p, kernel);
    expect(ranked.valid && same(ranked.items, want), what, k, 3U);
    for (std::uint32_t i = 0; i < exact.size(); ++i)
        if (asked[i]) expect(eb::mark(intervals[i], p.cut) != eb::Mark::out, "the ranked path never rescored an out item", i, k);
    expect(ranked.rescored == p.in.size() + p.band.size(), "ranked rescored count", ranked.rescored, k);
    return set.rescored;
}

// ---- 1. the contract ----

void contract_tests() {
    std::mt19937_64 rng(0x5eedU);
    unsigned cases = 0;
    for (unsigned trial = 0; trial < 4000U; ++trial) {
        const unsigned n = 1U + static_cast<unsigned>(rng() % 96U);
        const unsigned levels = 1U + static_cast<unsigned>(rng() % 12U);        // few levels: many exact ties
        const float radius_scale = static_cast<float>(rng() % 5U) * 0.75F;      // 0: the approximation is exact
        std::vector<float> exact(n);
        std::vector<eb::Interval> intervals(n);
        for (unsigned i = 0; i < n; ++i) {
            exact[i] = static_cast<float>(static_cast<int>(rng() % levels) - static_cast<int>(levels / 2U));
            if (rng() % 7U == 0U) exact[i] = -exact[i] * 0.0F;                    // both zeros
            if (rng() % 11U == 0U) {
                intervals[i] = eb::kMasked;
                continue;
            }
            const float below = radius_scale * static_cast<float>(rng() % 1000U) / 1000.0F;
            const float above = radius_scale * static_cast<float>(rng() % 1000U) / 1000.0F;
            intervals[i] = {exact[i] - below, exact[i] + above};
        }
        for (const unsigned k : {0U, 1U, 2U, n / 3U, n - 1U, n, n + 5U}) {
            check_case(intervals, exact, k, "contract");
            ++cases;
        }
    }
    std::printf("contract: %u random cases equal the brute-force exact top-k\n", cases);

    // Exact approximation (zero radius) and distinct values: nothing is rescored for the set.
    std::vector<float> exact(64);
    std::vector<eb::Interval> intervals(64);
    for (unsigned i = 0; i < 64U; ++i) {
        exact[i] = static_cast<float>((i * 37U) % 64U);
        intervals[i] = {exact[i], exact[i]};
    }
    expect(check_case(intervals, exact, 8U, "zero radius") == 0U, "a decided set needs no exact kernel");
    // A tie across the cut is undecidable by the approximation alone: it is rescored and the lower index wins.
    exact[3] = exact[40] = exact[41] = 1000.0F;
    for (const unsigned i : {3U, 40U, 41U}) intervals[i] = {1000.0F, 1000.0F};
    const auto p = eb::plan(intervals, 2U);
    const auto set = eb::select_set(intervals, p, [&](std::uint32_t id) { return exact[id]; });
    expect(set.valid && set.ids == std::vector<std::uint32_t>({3U, 40U}) && set.rescored == 3U, "tie across the cut");
}

// ---- 2. uniform radius ----

void uniform_band_tests() {
    namespace idx = strix::attn_core::idx;
    std::mt19937_64 rng(77U);
    unsigned band_items = 0;
    for (unsigned trial = 0; trial < 500U; ++trial) {
        // Dyadic scores and radius: a +- delta and t +- 2 delta are exact in FP32, so the two rules compare bitwise.
        const unsigned n = 8U + static_cast<unsigned>(rng() % 200U);
        const unsigned k = 1U + static_cast<unsigned>(rng() % (n - 1U));
        const float delta = 0.25F * static_cast<float>(rng() % 6U);
        std::vector<float> a(n);
        std::vector<eb::Interval> intervals(n);
        for (unsigned i = 0; i < n; ++i) {
            a[i] = 0.25F * static_cast<float>(static_cast<int>(rng() % 64U) - 32);
            intervals[i] = {a[i] - delta, a[i] + delta};
        }
        auto sorted = a;
        std::sort(sorted.begin(), sorted.end(), std::greater<>{});
        const float t = sorted[k - 1U];
        const auto cut = eb::cut(intervals, k);
        expect(cut.valid && cut.lower == t - delta && cut.upper == t + delta, "L = t - delta, U = t + delta", trial);
        for (unsigned i = 0; i < n; ++i) {
            const auto m = eb::mark(intervals[i], cut);
            expect((m == eb::Mark::band) == idx::in_band(a[i], t, delta), "band == the 2-delta band", trial, i);
            expect((m == eb::Mark::in) == idx::band_above(a[i], t, delta), "in == above the band", trial, i);
            band_items += m == eb::Mark::band;
        }
    }
    expect(band_items != 0U, "the uniform cases exercise the band");
}

// ---- 3. refusals ----

void refusal_tests() {
    std::vector<eb::Interval> intervals{{0.0F, 1.0F}, {2.0F, 3.0F}, {6.0F, 7.0F}, {1.5F, 4.5F}};
    const std::vector<float> exact{0.5F, 2.5F, 6.5F, 3.0F};
    expect(eb::plan(intervals, 2U).valid(), "baseline plan");
    for (const eb::Interval bad : {eb::Interval{std::nanf(""), 1.0F}, eb::Interval{0.0F, std::nanf("")},
                                   eb::Interval{0.0F, kInf}, eb::Interval{-kInf, 0.0F}, eb::Interval{2.0F, 1.0F},
                                   eb::Interval{std::nanf(""), -kInf}}) {
        auto broken = intervals;
        broken[1] = bad;
        const auto p = eb::plan(broken, 2U);
        expect(!p.valid(), "a non-finite or inverted interval refuses");
        expect(!eb::select_set(broken, p, [&](std::uint32_t id) { return exact[id]; }).valid &&
                   !eb::select_ranked(broken, p, [&](std::uint32_t id) { return exact[id]; }).valid,
               "an invalid plan selects nothing");
    }
    const auto p = eb::plan(intervals, 2U);
    expect(p.in == std::vector<std::uint32_t>({2U}) && p.band == std::vector<std::uint32_t>({1U, 3U}), "in and band");
    for (const float value : {std::nanf(""), kInf, -kInf}) {
        const auto set = eb::select_set(intervals, p, [&](std::uint32_t id) { return id == 3U ? value : exact[id]; });
        expect(!set.valid && !set.bound_violated && set.ids.empty(), "a non-finite exact value refuses");
    }
    // The exact value of item 3 lies outside its interval: the supplied bound was wrong.
    const auto set = eb::select_set(intervals, p, [&](std::uint32_t id) { return id == 3U ? 5.0F : exact[id]; });
    expect(!set.valid && set.bound_violated, "a violated bound refuses the set");
    const auto ranked = eb::select_ranked(intervals, p, [&](std::uint32_t id) { return id == 2U ? 3.5F : exact[id]; });
    expect(!ranked.valid && ranked.bound_violated && ranked.items.empty(), "a violated bound refuses the ranking");
    // Everything masked, and fewer eligible items than k.
    const std::vector<eb::Interval> none(5, eb::kMasked);
    const auto empty = eb::plan(none, 3U);
    expect(empty.valid() && empty.cut.all && eb::select_set(none, empty, [](std::uint32_t) { return 0.0F; }).ids.empty(),
           "all masked selects nothing");
    intervals.push_back(eb::kMasked);
    const auto few = eb::plan(intervals, 9U);
    const auto all = eb::select_set(intervals, few, [&](std::uint32_t id) { return exact[id]; });
    expect(few.cut.all && all.valid && all.rescored == 0U && all.ids == std::vector<std::uint32_t>({0U, 1U, 2U, 3U}),
           "k above the eligible count selects every eligible item without the exact kernel");
    expect(eb::gamma(128U) > 0x1p-17F && eb::gamma(128U) < 0x1.01p-17F, "gamma(128) is 128 u, rounded up");
    // A radius is a bound: negative (even below one ulp of the score) or NaN refuses; zero is the one-ulp interval.
    {
        const auto refused = [](float radius) {
            const std::vector<eb::Interval> row{eb::around(1.0F, radius), eb::around(0.5F, 0.0F)};
            return std::isnan(row[0].lower) && std::isnan(row[0].upper) && !eb::plan(row, 1U).valid();
        };
        expect(refused(-1.0e-9F) && refused(-0x1p-149F) && refused(-1.0F) &&
                   refused(-std::numeric_limits<float>::infinity()) && refused(std::numeric_limits<float>::quiet_NaN()),
               "a negative or NaN radius refuses, also below one ulp of the score");
        const eb::Interval zero = eb::around(1.0F, 0.0F), negative_zero = eb::around(1.0F, -0.0F);
        expect(zero.lower < 1.0F && zero.upper > 1.0F && negative_zero.lower == zero.lower && negative_zero.upper == zero.upper &&
                   eb::plan(std::vector<eb::Interval>{zero}, 1U).valid(),
               "a zero radius keeps the outward-rounded one-ulp interval");
        const std::vector<eb::Interval> wide{eb::around(1.0F, std::numeric_limits<float>::infinity())};
        expect(!eb::plan(wide, 1U).valid(), "an infinite radius refuses");
        expect(std::isinf(eb::gamma(1U << 22U)) && std::isinf(eb::gamma(1U << 24U)) && std::isfinite(eb::gamma((1U << 22U) - 1U)) &&
                   !eb::plan(std::vector<eb::Interval>{eb::around(1.0F, eb::reassociation_radius(1U << 22U, 1.0F))}, 1U).valid(),
               "gamma outside its domain (n >= 2^22) is +inf and its interval refuses");
    }
}

// ---- 4. screened LM head with a coded activation ----

constexpr float kCap = 30.0F;
constexpr unsigned kOrders = 4U;

float pairwise(const float* w, const float* x, unsigned n) {
    if (n == 1U) return w[0] * x[0];
    const unsigned h = n / 2U;
    return pairwise(w, x, h) + pairwise(w + h, x + h, n - h);
}

// The incumbent's FP32 dot in several summation forms; order 0 is the exact kernel the rescore runs.
float incumbent_dot(unsigned order, const float* w, const float* x, unsigned n) {
    float acc = 0.0F;
    switch (order) {
    case 0: for (unsigned k = 0; k < n; ++k) acc = std::fma(w[k], x[k], acc); return acc;
    case 1: for (unsigned k = 0; k < n; ++k) { const volatile float p = w[k] * x[k]; acc = acc + p; } return acc;
    case 2: for (unsigned k = n; k-- > 0U;) acc = std::fma(w[k], x[k], acc); return acc;
    default: return pairwise(w, x, n);
    }
}

// The screen: decoded plane weights times the (coded) activation, FP32, per-unit inner sums.
float screen_dot(const sh::Plane& plane, unsigned row, const float* x) {
    float acc = 0.0F;
    for (unsigned u = 0; u < plane.layout.width / sh::kUnit; ++u) {
        float inner = 0.0F;
        for (unsigned j = 0; j < sh::kUnit; ++j) {
            const unsigned k = u * sh::kUnit + j;
            inner = std::fma(static_cast<float>(sh::plane_code(plane, row, k)), x[k], inner);
        }
        acc = std::fma(sh::plane_scale(plane, row, u * sh::kUnit / sh::kGroup), inner, acc);
    }
    return acc;
}

struct HeadCase {
    const char* name;
    unsigned rows, width;
    float x_scale;
    float planted_cos;  // > 0: one row aligned with x (a peaked head)
    bool duplicates;    // exact and one-bit near ties with the planted row
};

struct HeadStats {
    double rescored[3] = {0.0, 0.0, 0.0};
    unsigned runs = 0;
};

void head_case(const HeadCase& hc, unsigned seed, HeadStats& stats) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0F, 1.0F);
    const unsigned n = hc.rows, width = hc.width;
    std::vector<float> x(width);
    for (auto& v : x) v = gauss(rng) * hc.x_scale;
    std::vector<std::uint16_t> w(std::size_t{n} * width);
    for (auto& v : w) v = bf16_encode(gauss(rng) * 0.05F);
    const auto weight = [&](unsigned row, unsigned k) { return u2f(std::uint32_t{w[std::size_t{row} * width + k]} << 16U); };
    if (hc.planted_cos > 0.0F) {
        double xn = 0.0, wn = 0.0;
        for (const float v : x) xn += static_cast<double>(v) * v;
        for (unsigned k = 0; k < width; ++k) wn += static_cast<double>(weight(5U, k)) * weight(5U, k);
        const auto a = static_cast<float>(static_cast<double>(hc.planted_cos) * std::sqrt(wn) / std::sqrt(xn));
        for (unsigned k = 0; k < width; ++k)
            w[std::size_t{7U} * width + k] =
                bf16_encode(weight(5U, k) * std::sqrt(1.0F - hc.planted_cos * hc.planted_cos) + a * x[k]);
    }
    if (hc.duplicates)
        for (unsigned i = 0; i < 6U && 21U + 3U * i < n; ++i) {
            std::copy_n(row_at(w, 7U, width), width, row_at(w, 20U + 3U * i, width));
            std::copy_n(row_at(w, 7U, width), width, row_at(w, 21U + 3U * i, width));
            w[std::size_t{21U + 3U * i} * width + (13U * i) % width] ^= 1U;
        }

    const auto plane = sh::build_plane(w, width, n, 8U);
    expect(plane.usable, "plane usable");
    const auto bound = sh::make_bound(width);
    const float nx = sh::inflated_norm(x, bound);

    // The full exact head: every row with the exact kernel (order 0), post-transform, shared pick.
    std::vector<float> wf(width), full(n);
    std::vector<std::vector<float>> incumbent(kOrders, std::vector<float>(n));
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned k = 0; k < width; ++k) wf[k] = weight(i, k);
        for (unsigned order = 0; order < kOrders; ++order) incumbent[order][i] = incumbent_dot(order, wf.data(), x.data(), width);
        full[i] = sh::softcap_g(incumbent[0][i], kCap);
    }
    const auto full_pick = sh::pick_reference(full);
    expect(full_pick.status == 0U, "the full head is finite");
    const auto exact_logit = [&](std::uint32_t row) { return full[row]; };

    // Screens: 0 reads the incumbent's activation (a cohort below the switch), 1 and 2 read an A8 activation with
    // one scale per row and per 32 elements (the cohort form above it).
    constexpr unsigned kScreens = 3U;
    constexpr unsigned kTop[] = {1U, 8U, 40U, 64U};
    std::vector<eb::Selected> first[std::size(kTop)];
    for (unsigned screen = 0; screen < kScreens; ++screen) {
        sh::CodedActivation coded;
        if (screen == 0U) coded = {true, x, 0.0F};
        else coded = sh::code_activation_a8(x, screen == 1U ? 0U : sh::kGroup);
        expect(coded.usable && sh::coded_guard_ok(nx, coded.error_norm, plane.max_amplitude), "coded activation usable");
        expect(screen == 0U || coded.error_norm > 0.0F, "the A8 activation differs from the incumbent's", screen);
        std::vector<eb::Interval> intervals(n);
        for (unsigned i = 0; i < n; ++i) {
            const float yhat = screen_dot(plane, i, coded.value.data());
            const float e = sh::coded_error_bound(nx, coded.error_norm, plane.residual[i], plane.amplitude[i], bound);
            if (screen == 0U)
                expect(e == sh::error_bound(nx, plane.residual[i], plane.amplitude[i], bound),
                       "an uncoded activation gives the screened head's own bound");
            float lo = 0.0F, hi = 0.0F;
            sh::interval(yhat, e, lo, hi);
            for (unsigned order = 0; order < kOrders; ++order)
                expect(incumbent[order][i] >= lo && incumbent[order][i] <= hi, "invariant: lo <= y <= hi", screen, i);
            intervals[i] = sh::softcap_interval(yhat, e, kCap);
        }
        for (unsigned t = 0; t < std::size(kTop); ++t) {
            const unsigned k = kTop[t];
            const auto p = eb::plan(intervals, k);
            const auto ranked = eb::select_ranked(intervals, p, exact_logit);
            expect(ranked.valid && same(ranked.items, brute(full, intervals, k)), "top-k equals the full exact head", screen, k);
            const auto set = eb::select_set(intervals, p, exact_logit);
            expect(set.valid && set.ids == ids_of(brute(full, intervals, k)), "top-k set equals the full exact head", screen, k);
            if (k == 1U && ranked.valid) {
                expect(ranked.items.size() == 1U && ranked.items[0].index == full_pick.token, "greedy token", screen);
                // The shared pick over the rescored rows gives the same token and status.
                std::vector<float> values;
                std::vector<std::uint32_t> ids;
                for (const auto id : p.in) { ids.push_back(id); values.push_back(full[id]); }
                for (const auto id : p.band) { ids.push_back(id); values.push_back(full[id]); }
                const auto pick = sh::pick_reference(values, ids);
                expect(pick.token == full_pick.token && pick.status == full_pick.status, "pick over the candidates", screen);
                stats.rescored[screen] += static_cast<double>(ranked.rescored) / n;
            }
            // No dependence on the cohort form: every screen returns the first screen's result, bit for bit.
            if (screen == 0U) first[t] = ranked.items;
            else expect(same(ranked.items, first[t]), "the result does not depend on the screen", screen, k);
        }
    }
    ++stats.runs;
}

void head_tests() {
    const HeadCase cases[] = {
        {"gaussian", 2048U, 256U, 1.0F, 0.0F, false},
        {"peaked", 2048U, 256U, 1.0F, 0.6F, false},
        {"peaked+ties", 2048U, 256U, 1.0F, 0.6F, true},
        {"wide", 1024U, 1024U, 3.0F, 0.45F, true},
        {"saturated", 1024U, 256U, 60.0F, 0.5F, true},   // logits beyond the softcap: many exact ties after G
        {"tiny", 512U, 64U, 1.0e-3F, 0.5F, true},
    };
    for (const auto& hc : cases) {
        HeadStats stats;
        for (unsigned seed = 1; seed <= 4U; ++seed) head_case(hc, seed * 101U, stats);
        std::printf("head %-12s rows %4u width %4u: greedy rescored fraction, float activation %.4f, A8 row scale %.4f, "
                    "A8 block scale %.4f\n", hc.name, hc.rows, hc.width, stats.rescored[0] / stats.runs,
                    stats.rescored[1] / stats.runs, stats.rescored[2] / stats.runs);
    }
    // A non-finite activation is refused before any screen runs.
    std::vector<float> bad(64, 1.0F);
    bad[9] = kInf;
    expect(!sh::code_activation_a8(bad, 32U).usable, "a non-finite activation keeps the full head");
    expect(!sh::coded_guard_ok(kInf, 0.0F, 1.0F) && !sh::coded_guard_ok(1.0F, std::nanf(""), 1.0F), "guard refuses non-finite norms");
    // A logit interval that reaches a non-finite post-transform refuses the plan.
    const std::vector<eb::Interval> wild{sh::softcap_interval(1.0F, kInf, kCap), sh::softcap_interval(0.0F, 0.5F, kCap)};
    expect(!eb::plan(wild, 1U).valid(), "an unbounded row refuses the plan");
}

// ---- 5. sparse block selection through a chained scorer ----

constexpr unsigned kDim = 128U, kPanel = 16U;

struct Scores {
    float exact, chained, sum_abs;
};

// One block score from BF16 operands. Every product of two BF16 values is exact in FP32 (8 x 8 significant bits).
// exact: eight 16-element panels, each summed from zero, the panel sums added in order (the incumbent scorer).
// chained: one running sum carried through the panels (the previous sum is the next panel's addend).
Scores score(const float* q, const float* key) {
    Scores out{0.0F, 0.0F, 0.0F};
    for (unsigned panel = 0; panel < kDim / kPanel; ++panel) {
        float local = 0.0F;
        for (unsigned e = 0; e < kPanel; ++e) {
            const volatile float product = q[panel * kPanel + e] * key[panel * kPanel + e];
            local = local + product;
            out.chained = out.chained + product;
            out.sum_abs = out.sum_abs + std::fabs(product);
        }
        out.exact = out.exact + local;
    }
    return out;
}

struct BlockCase {
    const char* name;
    unsigned blocks, top_k;
    float cluster;     // > 0: this fraction of the keys are copies of one high-scoring key that differ only where
                       // the query is tiny, so their scores crowd the cut closer than the radius
    bool duplicates;   // exact copies of keys: ties across the cut
    bool masked;       // some blocks do not count
};

void block_case(const BlockCase& bc, unsigned seed, double& rescored_fraction, unsigned& differing) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0F, 1.0F);
    std::vector<float> q(kDim), keys(std::size_t{bc.blocks} * kDim);
    for (auto& v : q) v = bf16_round(gauss(rng));
    for (auto& v : keys) v = bf16_round(gauss(rng));
    const auto clustered = static_cast<unsigned>(bc.cluster * static_cast<float>(bc.blocks));
    if (clustered != 0U) {
        q[0] = 0x1p-14F;
        for (unsigned e = 1; e < kDim; ++e) keys[e] = q[e];  // block 0 is aligned with the query
    }
    for (unsigned b = 1; b <= clustered; ++b) {
        const std::size_t at = std::size_t{(b * 7919U) % bc.blocks} * kDim;
        for (unsigned e = 0; e < kDim; ++e) keys[at + e] = keys[e];
        keys[at] = bf16_round(gauss(rng));
    }
    if (bc.duplicates)
        for (unsigned b = 0; b < bc.blocks / 16U; ++b)
            std::copy_n(row_at(keys, (b * 31U) % bc.blocks, kDim), kDim, row_at(keys, (b * 131U + 17U) % bc.blocks, kDim));

    double qn2 = 0.0;
    for (const float v : q) qn2 += static_cast<double>(v) * v;
    const float qn = sh::up_float(std::sqrt(qn2) * (1.0 + 1.0e-6));

    std::vector<float> exact(bc.blocks);
    std::vector<eb::Interval> tight(bc.blocks), norm(bc.blocks);
    for (unsigned b = 0; b < bc.blocks; ++b) {
        const float* key = keys.data() + std::size_t{b} * kDim;
        const auto s = score(q.data(), key);
        exact[b] = s.exact;
        differing += s.exact != s.chained;
        if (bc.masked && b % 13U == 5U) {
            tight[b] = norm[b] = eb::kMasked;
            exact[b] = -kInf;
            continue;
        }
        // Two radii a binding can use: the block's own sum of magnitudes, and the norm product a device has at hand.
        double kn2 = 0.0;
        for (unsigned e = 0; e < kDim; ++e) kn2 += static_cast<double>(key[e]) * key[e];
        const float kn = sh::up_float(std::sqrt(kn2) * (1.0 + 1.0e-6));
        tight[b] = eb::around(s.chained, eb::reassociation_radius(kDim, s.sum_abs * (1.0F + 0x1p-16F)));
        norm[b] = eb::around(s.chained, eb::reassociation_radius(kDim, qn * kn));
        expect(s.exact >= tight[b].lower && s.exact <= tight[b].upper, "exact scorer inside the tight radius", b);
        expect(norm[b].lower <= tight[b].lower && norm[b].upper >= tight[b].upper, "the norm radius contains the tight one", b);
    }
    for (const unsigned k : {bc.top_k, 1U, bc.top_k / 2U + 1U}) {
        check_case(tight, exact, k, bc.name);
        const unsigned rescored = check_case(norm, exact, k, bc.name);
        if (k == bc.top_k) rescored_fraction += static_cast<double>(rescored) / bc.blocks;
    }
}

void block_tests() {
    const BlockCase cases[] = {
        {"blocks", 4096U, 64U, 0.0F, false, false},
        {"blocks long", 20000U, 256U, 0.0F, false, false},
        {"blocks masked", 4096U, 64U, 0.0F, false, true},
        {"blocks ties", 4096U, 64U, 0.0F, true, true},
        {"blocks crowded", 4096U, 64U, 0.25F, true, false},
    };
    for (const auto& bc : cases) {
        double fraction = 0.0;
        unsigned differing = 0;
        constexpr unsigned kSeeds = 3U;
        for (unsigned seed = 1; seed <= kSeeds; ++seed) block_case(bc, seed * 7U, fraction, differing);
        fraction /= kSeeds;
        std::printf("%-15s %5u blocks, top-%-3u: chained != exact on %u scores; exact set recovered, rescored fraction %.5f\n",
                    bc.name, bc.blocks, bc.top_k, differing / kSeeds, fraction);
        expect(differing != 0U, "the two associations differ, so the rescore is not vacuous");
        if (bc.cluster != 0.0F) expect(fraction > 0.5 * bc.cluster, "the crowded case rescored its cluster");
        // On unclustered scores the band stays a small fraction of the blocks (the gain condition of the lever).
        if (bc.cluster == 0.0F && !bc.duplicates) expect(fraction < 0.01, "rescored fraction stays small");
    }
}

}  // namespace

int main() {
    contract_tests();
    uniform_band_tests();
    refusal_tests();
    head_tests();
    block_tests();
    if (failures != 0) {
        std::fprintf(stderr, "exact boundary rescore tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("exact boundary rescore tests PASS\n");
    return 0;
}
