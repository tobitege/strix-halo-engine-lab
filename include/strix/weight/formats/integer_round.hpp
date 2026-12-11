#pragma once

#include <cfenv>
#include <cmath>

namespace strix::weight::lowbit {

// The clip search runs its FP32 error sums in round-to-nearest whatever the caller's mode, so a staged source and the
// digest of its bytes agree on every thread; the caller's mode is restored afterwards.
class NearestRounding {
public:
    NearestRounding() : saved_(std::fegetround()) {
        if (saved_ != FE_TONEAREST) std::fesetround(FE_TONEAREST);
    }
    ~NearestRounding() {
        if (saved_ != FE_TONEAREST) std::fesetround(saved_);
    }
    NearestRounding(const NearestRounding&) = delete;
    NearestRounding& operator=(const NearestRounding&) = delete;

private:
    int saved_;
};

// Code of w for the stored scale s > 0: w / s rounded to nearest, ties to even, clamped to [qmin, qmax]. Exact: the
// candidate n from the double reciprocal inv ~ 1 / s is corrected against exact products (n * s and (n + 1/2) * s need
// at most 7 + 11 significant bits), so neither the reciprocal's rounding nor the rounding mode can move a tie.
namespace detail {
template <class Storage>
inline int quantise(float w, double s, double inv) {
    const double a = std::fabs(static_cast<double>(w));
    constexpr double saturate = static_cast<double>(-Storage::qmin) + 1.0;
    if (a >= saturate * s) return w < 0.0F ? Storage::qmin : Storage::qmax;
    auto n = static_cast<int>(a * inv);
    if (static_cast<double>(n) * s > a) --n;
    else if (static_cast<double>(n + 1) * s <= a) ++n;
    const double mid = (static_cast<double>(n) + 0.5) * s;
    if (a > mid || (a == mid && (n & 1) != 0)) ++n;
    const int q = w < 0.0F ? -n : n;
    return q > Storage::qmax ? Storage::qmax : q < Storage::qmin ? Storage::qmin : q;
}
}  // namespace detail
template <class Storage>
inline int quantise(float w, float s) {
    const auto sd = static_cast<double>(s);
    return detail::quantise<Storage>(w, sd, 1.0 / sd);
}

} // namespace strix::weight::lowbit
