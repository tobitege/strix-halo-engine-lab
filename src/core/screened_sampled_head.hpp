#pragma once

#include "core/screened_head.hpp"
#include "strix/token_sampling.hpp"

#include <functional>

namespace strix::core::screened_head {

// Bounds on the transformed logits, in original token-id order. Invalid bounds
// give an empty candidate list, which requests the full head.
struct LogitInterval { float lower, upper; };

inline std::vector<std::uint32_t> sampled_candidates(std::span<const LogitInterval> limits,
    const TokenSamplingPolicy& policy, std::uint64_t position) {
    if (limits.size() > std::numeric_limits<std::uint32_t>::max()) return {};
    float max_lower = -std::numeric_limits<float>::infinity(), max_upper = max_lower;
    for (const auto& limit : limits) {
        if (!(std::isfinite(limit.lower) && std::isfinite(limit.upper) && limit.lower <= limit.upper)) return {};
        max_lower = std::max(max_lower, limit.lower);
        max_upper = std::max(max_upper, limit.upper);
    }
    const double cutoff = token_sampling_logit_cutoff(policy);
    const auto lower_offset = [&](const LogitInterval& l) {
        return token_sampling_logit_offset(l.lower, max_upper, policy.temperature);
    };
    const auto upper_offset = [&](const LogitInterval& l) {
        return token_sampling_logit_offset(l.upper, max_lower, policy.temperature);
    };

    // Each offset bound uses the opposite endpoint of the row maximum.
    // Subtract/divide/add use the same monotone FP64 operations as the full draw.
    double rank_floor = cutoff;
    if (policy.top_k != 0U && policy.top_k < limits.size()) {
        std::vector<double> lower;
        lower.reserve(limits.size());
        for (const auto& l : limits) lower.push_back(lower_offset(l));
        // At least k exact offsets reach this value. Keep equality for the ID tie-break.
        const auto k = lower.begin() + (policy.top_k - 1U);
        std::nth_element(lower.begin(), k, lower.end(), std::greater<>{});
        rank_floor = std::max(rank_floor, *k);
    }

    const bool race = policy.top_k == 0U && policy.top_p == 1.0F;
    double race_floor = -std::numeric_limits<double>::infinity();
    if (race) {
        for (std::uint32_t i = 0; i < limits.size(); ++i) {
            const double lo = lower_offset(limits[i]);
            // The floor must come from a token guaranteed to survive the cutoff.
            if (lo >= cutoff)
                race_floor = std::max(race_floor, lo + keyed_token_sampling_noise(policy.seed, position, i));
        }
    }
    std::vector<std::uint32_t> ids;
    for (std::uint32_t i = 0; i < limits.size(); ++i) {
        // Preserve the exact row maximum even if its race score cannot win.
        if (limits[i].upper >= max_lower) {
            ids.push_back(i);
            continue;
        }
        const double hi = upper_offset(limits[i]);
        if (hi < rank_floor) continue;
        // Top-p mass and top-k membership need their eligible competitors, even if they cannot win the race.
        if (!race || hi + keyed_token_sampling_noise(policy.seed, position, i) >= race_floor) ids.push_back(i);
    }
    return ids;
}

// Host binding. exact_logit(id) evaluates the incumbent row dot and its post-transform.
// The plane contributes only bounds. Only the incumbent's exact logits participate in the draw.
template <class ExactLogit>
TokenDecision decide_screened_sample(const Plane& plane, std::span<const float> x, float softcap,
    TokenSampler& sampler, std::uint64_t position, const TokenDraft* draft, ExactLogit&& exact_logit) {
    if (x.size() != plane.layout.width) throw std::invalid_argument("screened sampled head: activation width");
    std::vector<std::uint32_t> ids;
    if (sampler.keyed() && plane.usable && softcap > 0.0F && std::isfinite(softcap)) {
        const auto bound = make_bound(plane.layout.width);
        const float nx = inflated_norm(x, bound);
        if (guard_ok(nx, plane.max_amplitude)) {
            std::vector<LogitInterval> limits(plane.rows);
            for (unsigned row = 0; row < plane.rows; ++row) {
                float yhat = 0.0F;
                for (unsigned k = 0; k < plane.layout.width; ++k)
                    yhat = std::fma(plane_element(plane, row, k), x[k], yhat);
                const float error = error_bound(nx, plane.residual[row], plane.amplitude[row], bound);
                float lo, hi;
                interval(yhat, error, lo, hi);
                limits[row] = {softcap_g(lo, softcap), softcap_g(hi, softcap)};
            }
            ids = sampled_candidates(limits, sampler.policy(), position);
        }
    }
    std::vector<float> logits;
    if (ids.empty()) {
        logits.reserve(plane.rows);
        for (unsigned row = 0; row < plane.rows; ++row) logits.push_back(exact_logit(row));
        return sampler.decide(logits, position, draft);
    }
    logits.reserve(ids.size());
    for (const auto id : ids) logits.push_back(exact_logit(id));
    return sampler.decide_keyed_candidates(logits, ids, position, draft);
}

} // namespace strix::core::screened_head
