#pragma once
// Exact top-k through approximate scores: the shared boundary band contract (backend-neutral, no HIP/CUDA code).
//
// A discrete choice (the argmax or the top-k of a row of scores) is taken from scores that a cheap form computed
// approximately, and only the items whose membership the approximation cannot decide are computed again with the
// exact kernel. The choice is then the exact kernel's own, bit for bit, whatever the cheap form was: its arithmetic,
// its operand coding and the cohort it ran in can change which items are rescored, never the result.
//
// Contract. Item i has an exact score x_i (the incumbent kernel's own result, after any monotone non-decreasing
// post-transform) and the cheap form supplies an interval lower_i <= x_i <= upper_i. With
//   L = the k-th largest lower bound and U = the k-th largest upper bound over the eligible items:
//   upper_i < L  ->  i is not in the exact top-k. At least k items have lower >= L, i is not one of them
//                    (lower_i <= upper_i < L), and each of them has x >= L > x_i. The inequality is strict, so no
//                    tie rule can bring i back.
//   lower_i > U  ->  i is in the exact top-k under every tie rule. An item j != i with x_j >= x_i has
//                    upper_j >= x_j >= x_i >= lower_i > U, and at most k - 1 items (i among them) have upper > U.
//   otherwise    ->  i is in the band.
// The exact top-k is then the "in" items plus the best k - |in| band items by the exact order (value descending,
// index ascending): the items outside never enter and the items inside always do, so the band competes only with
// itself, on exact values. select_set() rescored the band alone and returns the exact set; select_ranked() also
// rescored the "in" items and returns the exact (value, index) order with exact values, for a consumer that reads
// the values (a sampler's top-k support) or the rank.
//
// A uniform radius is the special case the split-query index scorer already uses (attn_core/index_score_band.hpp):
// with |a_i - x_i| <= delta and t the k-th largest a, L = t - delta and U = t + delta, so "out" is a_i < t - 2 delta,
// "in" is a_i > t + 2 delta and the band is |a_i - t| <= 2 delta.
//
// Refusals. A NaN, an infinite or an inverted interval makes the plan invalid, and so does an exact value that is
// not finite or lies outside its interval (the bound was wrong for that item): the caller then runs its full exact
// path. An item with upper == -inf is masked: it is never selected and never rescored.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_EXACT_BOUNDARY_HD __host__ __device__
#else
#define STRIX_EXACT_BOUNDARY_HD
#endif

namespace strix::core::exact_boundary {

struct Interval {
    float lower, upper;
};

inline constexpr Interval kMasked{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};

STRIX_EXACT_BOUNDARY_HD constexpr bool masked(Interval v) noexcept {
    return v.upper == -std::numeric_limits<float>::infinity();
}

// The exact order of every selector bound to this contract: the larger value first, equal values (both zeros are
// equal) the lower index first.
STRIX_EXACT_BOUNDARY_HD constexpr bool ranks_before(float value_a, std::uint32_t index_a, float value_b,
                                                    std::uint32_t index_b) noexcept {
    return value_a > value_b || (value_a == value_b && index_a < index_b);
}

enum class Mark : std::uint8_t { out, band, in };

struct Cut {
    bool valid = false;      // false: run the full exact path
    bool all = false;        // at most k eligible items: each of them is selected and nothing is undecided
    unsigned eligible = 0;   // items that are not masked
    float lower = 0.0F;      // L, the k-th largest lower bound
    float upper = 0.0F;      // U, the k-th largest upper bound
};

STRIX_EXACT_BOUNDARY_HD constexpr Mark mark(Interval v, const Cut& cut) noexcept {
    if (masked(v)) return Mark::out;
    if (cut.all) return Mark::in;
    if (v.upper < cut.lower) return Mark::out;
    return v.lower > cut.upper ? Mark::in : Mark::band;
}

// The two order statistics of the contract. k == 0 selects nothing (valid, every item out).
inline Cut cut(std::span<const Interval> intervals, unsigned k) {
    Cut out;
    std::vector<float> lower, upper;
    lower.reserve(intervals.size());
    upper.reserve(intervals.size());
    for (const auto& v : intervals) {
        if (masked(v) && v.lower == v.upper) continue;
        if (!(std::isfinite(v.lower) && std::isfinite(v.upper) && v.lower <= v.upper)) return out;
        lower.push_back(v.lower);
        upper.push_back(v.upper);
    }
    out.valid = true;
    out.eligible = static_cast<unsigned>(lower.size());
    if (k == 0U) {
        out.lower = out.upper = std::numeric_limits<float>::infinity();
        return out;
    }
    if (out.eligible <= k) {
        out.all = true;
        return out;
    }
    const auto kth = static_cast<std::ptrdiff_t>(k - 1U);
    std::nth_element(lower.begin(), lower.begin() + kth, lower.end(), std::greater<>{});
    std::nth_element(upper.begin(), upper.begin() + kth, upper.end(), std::greater<>{});
    out.lower = lower[k - 1U];
    out.upper = upper[k - 1U];
    return out;
}

struct Plan {
    Cut cut;
    unsigned k = 0;
    std::vector<std::uint32_t> in, band;  // ascending index
    [[nodiscard]] bool valid() const noexcept { return cut.valid; }
    // Slots the band fills. valid() implies take() <= band.size().
    [[nodiscard]] unsigned take() const noexcept {
        const auto certain = static_cast<unsigned>(in.size());
        return certain >= k ? 0U : std::min(k - certain, static_cast<unsigned>(band.size()));
    }
    // True when the approximate scores decided the set on their own (no item needs the exact kernel for it).
    [[nodiscard]] bool set_decided() const noexcept { return take() == band.size(); }
};

inline Plan plan(std::span<const Interval> intervals, unsigned k) {
    Plan out;
    out.k = k;
    if (intervals.size() > std::numeric_limits<std::uint32_t>::max()) return out;
    out.cut = cut(intervals, k);
    if (!out.cut.valid) return out;
    for (std::uint32_t i = 0; i < intervals.size(); ++i) {
        const auto m = mark(intervals[i], out.cut);
        if (m == Mark::in) out.in.push_back(i);
        else if (m == Mark::band) out.band.push_back(i);
    }
    // The proof gives |in| <= k and |in| + |band| >= min(k, eligible); anything else is a defect of the caller's
    // intervals that the checks above did not see, and is refused rather than selected from.
    if (out.in.size() > k || out.in.size() + out.band.size() < std::min<std::size_t>(k, out.cut.eligible)) out.cut.valid = false;
    return out;
}

struct Selected {
    std::uint32_t index;
    float value;  // the exact kernel's value
};

struct Set {
    bool valid = false;
    bool bound_violated = false;       // an exact value left its interval: the supplied bound is wrong
    unsigned rescored = 0;             // items the exact kernel computed
    std::vector<std::uint32_t> ids;    // the exact top-k set, ascending index
};

struct Ranked {
    bool valid = false;
    bool bound_violated = false;
    unsigned rescored = 0;
    std::vector<Selected> items;       // the exact top-k, exact order, exact values
};

namespace detail {
// Exact values of `ids`, checked against their intervals. False: refuse (a non-finite value or a violated bound).
template <class Exact>
bool rescore(std::span<const Interval> intervals, std::span<const std::uint32_t> ids, Exact& exact,
             std::vector<Selected>& out, bool& bound_violated) {
    for (const auto id : ids) {
        const float value = exact(id);
        if (!std::isfinite(value)) return false;
        if (value < intervals[id].lower || value > intervals[id].upper) {
            bound_violated = true;
            return false;
        }
        out.push_back({id, value});
    }
    return true;
}
inline void rank(std::vector<Selected>& items) {
    std::sort(items.begin(), items.end(), [](const Selected& a, const Selected& b) {
        return ranks_before(a.value, a.index, b.value, b.index);
    });
}
}  // namespace detail

// The exact top-k set. exact(index) is the incumbent kernel's score of one item; it is called for band items only,
// and not at all when the plan already decided the set.
template <class Exact>
Set select_set(std::span<const Interval> intervals, const Plan& p, Exact&& exact) {
    Set out;
    if (!p.valid() || intervals.size() > std::numeric_limits<std::uint32_t>::max()) return out;
    out.ids = p.in;
    if (p.set_decided()) {
        out.ids.insert(out.ids.end(), p.band.begin(), p.band.end());
    } else {
        std::vector<Selected> band;
        band.reserve(p.band.size());
        if (!detail::rescore(intervals, p.band, exact, band, out.bound_violated)) {
            out.ids.clear();
            return out;
        }
        out.rescored = static_cast<unsigned>(band.size());
        detail::rank(band);
        for (unsigned i = 0; i < p.take(); ++i) out.ids.push_back(band[i].index);
    }
    std::sort(out.ids.begin(), out.ids.end());
    out.valid = true;
    return out;
}

// The exact top-k in the exact order with exact values: the "in" items are computed too.
template <class Exact>
Ranked select_ranked(std::span<const Interval> intervals, const Plan& p, Exact&& exact) {
    Ranked out;
    if (!p.valid() || intervals.size() > std::numeric_limits<std::uint32_t>::max()) return out;
    std::vector<Selected> band;
    out.items.reserve(p.in.size() + p.take());
    band.reserve(p.band.size());
    if (!detail::rescore(intervals, p.in, exact, out.items, out.bound_violated) ||
        !detail::rescore(intervals, p.band, exact, band, out.bound_violated)) {
        out.items.clear();
        return out;
    }
    out.rescored = static_cast<unsigned>(out.items.size() + band.size());
    detail::rank(band);
    out.items.insert(out.items.end(), band.begin(), band.begin() + static_cast<std::ptrdiff_t>(p.take()));
    detail::rank(out.items);
    out.valid = true;
    return out;
}

// ---- Bounds the bindings share ----

// gamma(n) = n u / (1 - n u), u = 2^-24, rounded up: the relative error of an FP32 sum of n terms against the sum
// of their magnitudes, for any association and with or without contraction, when every addition rounds once to
// nearest. Valid for n < 2^22; beyond that the bound is not established and gamma returns +inf, which every
// interval built from it carries into a refused plan.
inline float gamma(unsigned n) {
    if (n >= (1U << 22U)) return std::numeric_limits<float>::infinity();
    const double m = static_cast<double>(n) * 0x1p-24;
    const double g = m / (1.0 - m);
    const auto f = static_cast<float>(g);
    return static_cast<double>(f) < g ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
}

// Radius between two FP32 evaluations of one sum of `terms` exactly representable products (the same operands in
// another association: panels summed afterwards against a running sum carried through): each is within
// gamma(terms) * sum |p| of the real sum. sum_abs may be any upper bound of sum |p|, for example |q|_2 |k|_2. The
// final factor covers the rounding of this expression; the absolute term covers sums that underflow.
inline float reassociation_radius(unsigned terms, float sum_abs) {
    return 2.0F * gamma(terms) * sum_abs * (1.0F + 0x1p-20F) + static_cast<float>(terms) * 0x1p-125F;
}

// Outward-rounded interval of an approximate score a with |a - x| <= radius. A radius that is negative or NaN is not
// a bound: the interval is NaN and the plan refuses. Without this, a negative radius below one ulp of the score
// (-1e-9 around 1.0) survived the outward rounding as a valid one-ulp interval.
inline Interval around(float approximate, float radius) {
    if (!(radius >= 0.0F))
        return {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    return {std::nextafter(approximate - radius, -std::numeric_limits<float>::infinity()),
            std::nextafter(approximate + radius, std::numeric_limits<float>::infinity())};
}

}  // namespace strix::core::exact_boundary

#undef STRIX_EXACT_BOUNDARY_HD
