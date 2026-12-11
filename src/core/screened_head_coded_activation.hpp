#pragma once
// Screened LM head with a coded activation: the bound that lets an 8-bit activation form (the A8 cohort head) be the
// screen of the exact head instead of a bit-changing replacement for it (backend-neutral, no HIP/CUDA code).
//
// screened_head.hpp bounds a screen that codes the weights and reads the incumbent's activation x. A cohort form
// also codes the activation: x_hat_k = s_b * c_k with one scale per block and 8-bit codes c. For row i, with
// w_hat_i the screen's weights (w_hat_i = w_i when the screen reads the incumbent's rows), in reals
//   y*_i - y^*_i = (w_i - w_hat_i) . x + w_hat_i . (x - x_hat),   so
//   |y*_i - y^*_i| <= R_i ||x|| + ||w_hat_i|| ||x - x_hat||                       (Cauchy-Schwarz, twice)
// and the two FP32 evaluations add  gamma(2n) (||w_i|| ||x|| + ||w_hat_i|| ||x_hat||)  as in screened_head.hpp.
// With A_i = ||w_i|| + ||w_hat_i|| >= ||w_hat_i|| (the stored amplitude) and ||x_hat|| <= ||x|| + ||x - x_hat||:
//   |y_i - y_hat_i| <= ||x|| (R_i + gamma A_i) + ||x - x_hat|| A_i (1 + gamma)  (+ underflow slack).
// The first term is screened_head::error_bound; the second is the price of coding the activation. It holds for the
// incumbent's own FP32 result in any summation order, and for any screen that multiplies exactly w_hat by exactly
// x_hat and accumulates in FP32 with at most 2n roundings (an integer dot scaled afterwards has fewer).
//
// The intervals feed core/exact_boundary_rescore.hpp after the head's monotone post-transform. The token (k = 1) and
// a sampler's top-k support are then the exact head's: they do not depend on the activation coding, on its block
// size or on the number of rows the cohort launched, because none of those reaches the values that decide.
#include "core/exact_boundary_rescore.hpp"
#include "core/screened_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace strix::core::screened_head {

// Host reference of an 8-bit coded activation: per `block` elements one FP32 scale max|x| / 127 and codes
// round(x / s) in [-127, 127]; block == 0 codes the whole row with one scale.
struct CodedActivation {
    bool usable = false;       // false: a non-finite activation (the caller keeps the full head)
    std::vector<float> value;  // x_hat, exactly s * c in FP32
    float error_norm = 0.0F;   // ||x - x_hat||_2, rounded up
};

inline CodedActivation code_activation_a8(std::span<const float> x, unsigned block) {
    CodedActivation out;
    out.value.assign(x.size(), 0.0F);
    const std::size_t step = block == 0U ? std::max<std::size_t>(x.size(), 1U) : block;
    double d2 = 0.0;
    for (std::size_t begin = 0; begin < x.size(); begin += step) {
        const std::size_t end = std::min(x.size(), begin + step);
        float mx = 0.0F;
        for (std::size_t k = begin; k < end; ++k) {
            if (!std::isfinite(x[k])) return out;
            mx = std::max(mx, std::fabs(x[k]));
        }
        const float s = mx / 127.0F;
        for (std::size_t k = begin; k < end; ++k) {
            int c = 0;
            if (s > 0.0F) c = std::clamp(static_cast<int>(std::lround(static_cast<double>(x[k]) / s)), -127, 127);
            // |c| <= 127 and s are exact in FP32 and so is their product up to one rounding; x_hat is defined as the
            // rounded product, which is what a device form that scales codes in FP32 holds.
            out.value[k] = s * static_cast<float>(c);
            const double d = static_cast<double>(x[k]) - static_cast<double>(out.value[k]);
            d2 += d * d;
        }
    }
    // Double sums of squares carry a relative error far below 1e-9; inflate before rounding up.
    out.error_norm = up_float(std::sqrt(d2) * (1.0 + 1.0e-6));
    out.usable = std::isfinite(out.error_norm);
    return out;
}

// e_i for a screen that reads the coded activation: nx is the inflated ||x|| (inflated_norm), ndx the rounded-up
// ||x - x_hat||. With ndx == 0 this is error_bound(). About ten FP32 roundings, covered by `margin` (1 + 2^-20).
inline float coded_error_bound(float nx, float ndx, float residual, float amplitude, const Bound& b) {
    return (nx * (residual + b.gamma * amplitude) + ndx * (amplitude * (1.0F + b.gamma))) * b.margin + b.abs_slack;
}

// The screened step may run: screened_head's own guard on both norms.
inline bool coded_guard_ok(float nx, float ndx, float max_amplitude) {
    return std::isfinite(nx) && std::isfinite(ndx) && guard_ok(nx + ndx, max_amplitude);
}

// Interval of softcap(bf16(y_i)) from the screen's logit and its bound: the post-transform is monotone
// non-decreasing, so the endpoints transform directly. A non-finite endpoint makes the plan refuse.
inline exact_boundary::Interval softcap_interval(float yhat, float e, float cap) {
    float lo = 0.0F, hi = 0.0F;
    interval(yhat, e, lo, hi);
    return {softcap_g(lo, cap), softcap_g(hi, cap)};
}

}  // namespace strix::core::screened_head
