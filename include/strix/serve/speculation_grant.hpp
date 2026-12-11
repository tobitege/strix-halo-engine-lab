#pragma once

// Served speculation floor (FAST/TURBO). One rule for every drafter source
// (named file or discovered), every backend and every cohort width:
//
//   a round that may draft (drafter bound, verify room, no prompt hold) never
//   falls back to plain because of a price. A price may still choose a deeper
//   depth; when it says "plain" the round drafts at the floor depth instead.
//
// Why: in FAST/TURBO the target verify uses the same bound arithmetic for a
// plain row and a drafted row, so the emitted ids do not depend on the depth,
// on the width or on the price (scheduling only). The prices the scheduler
// holds are startup samples on synthetic prompts (acceptance near zero) and
// live wall clocks, which repeatedly bought plain at every width above one.
// A fixed small depth per lane is what a fixed-K server does at every width;
// the per-width cap stays the model's static by-live table.
//
// EXACT keeps its own schedule (exact policy, batch invariance), structural
// refusals keep plain: no drafter, no verify room, prompt admission holds,
// co-forward without windows, startup trials, explicit fixed plans.
//
// Binding: an engine opts in with CohortConfig::speculation_floor
// (Inkling binds it in FAST/TURBO, the other engines keep their price).
// STRIX_SERVE_SPEC_FLOOR=1 forces it on for any engine, 0 forces it off.
//
// The floor is not blind:
//   - a probe never floors: the plain arm of a depth policy is measured first,
//     so a cheaper deeper depth can still win against it;
//   - a round without a quote (queue, prefill turn, unsampled width, long
//     context) drafts at the floor depth instead of staying plain;
//   - SpeculationFloorGuard keeps a live ms/token of plain and of floored
//     rounds per (live width, context band); a key whose floored rounds keep
//     losing (kLossStreak losing rounds in a row) suspends the floor (bounded
//     backoff) and re-probes; a plain probe is due every kPlainProbeRounds
//     floored rounds, so the exit follows the traffic;
//   - a probe is requested only in a round that can be sampled (no prompt
//     rows, riders or windows), otherwise the round floors: traffic with a
//     prefill in every round never stays plain;
//   - a plain round right after a drafted round pays its successor draft: it
//     is not a plain sample (the probe stays due, the next plain round counts);
//   - a key seen for the first time inherits the rates of the nearest key
//     that has plain samples, so briefly visited widths of a ragged drain
//     draft at once instead of spending their first rounds plain;
//   - wide rounds are never floored: their measured wide decision stands.

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace strix::serve {

inline constexpr std::uint32_t kSpeculationFloorDepth = 1U;

struct SpeculationFloorInputs {
    bool enabled = true;          // STRIX_SERVE_SPEC_FLOOR
    bool exact_schedule = false;  // EXACT tier: never floored
    bool startup_trial = false;   // a pricing trial forces its own depth
    std::uint32_t width = 0U;     // decoding lanes of the round
    std::uint32_t cap = 0U;       // structural draft cap after every non-price limit (0 = refused)
};

// Depth the round drafts at when its price chose plain (0 = no floor).
// Source independent by construction: the drafter source is not an input.
[[nodiscard]] constexpr std::uint32_t speculation_floor(const SpeculationFloorInputs& in) noexcept {
    if (!in.enabled || in.exact_schedule || in.startup_trial || in.width < 2U || in.cap == 0U) return 0U;
    return std::min(kSpeculationFloorDepth, in.cap);
}

// Lanes of a verified round whose commit keeps a strict prefix of the window
// (0 < keep < rows): the commits that restore and replay an untaped window.
template <class Keep, class Groups>
[[nodiscard]] std::uint32_t partial_commit_lanes(const Keep& keep, const Groups& groups) noexcept {
    std::uint32_t lanes = 0U;
    const auto n = std::min(std::size(keep), std::size(groups));
    for (std::size_t k = 0U; k < n; ++k) {
        const auto kept = static_cast<std::uint32_t>(keep[k]);
        lanes += kept != 0U && kept < static_cast<std::uint32_t>(groups[k].rows) ? 1U : 0U;
    }
    return lanes;
}

// The engine binding is the default; STRIX_SERVE_SPEC_FLOOR=1/0 overrides it either way. EXACT never floors.
[[nodiscard]] inline bool speculation_floor_enabled(bool engine_binds, bool exact_schedule) {
    const bool on = envcfg::flag("STRIX_SERVE_SPEC_FLOOR", engine_binds, EnvFlagMatch::exact);
    return on && !exact_schedule;
}

// A depth policy's choice is floored only when it is a decision, never a probe: the probe of the plain arm (or its
// periodic re-probe) runs as asked, otherwise arm 0 stays unmeasured and the floor pins depth 1 for ever.
[[nodiscard]] constexpr bool floors_depth_choice(std::uint32_t depth, bool probe, std::uint32_t floor) noexcept {
    return floor != 0U && depth == 0U && !probe;
}

// Live exit of the floor for one cohort width (the key is the live width; the ids never depend on it: in the tiers
// that bind the floor the verify arithmetic is the same for a plain and a drafted row, so this is scheduling only).
// Samples are clean decode rounds (no prompt rows, riders, captures); the unit is wall ms per committed token, i.e.
// the served tok/s of the width with and without the floor.
class SpeculationFloorGuard {
public:
    enum class Decision : std::uint8_t { floor, plain_probe, suspended };

    static constexpr std::uint32_t kMinPlainSamples = 2U;     // plain rounds before the first floored decision
    static constexpr std::uint32_t kMinFloorSamples = 8U;     // floored rounds before a loss can be declared
    static constexpr std::uint32_t kPlainProbeRounds = 64U;   // one plain probe per this many floored rounds
    static constexpr std::uint32_t kSuspendRounds = 64U;      // first suspension; doubles per consecutive loss
    static constexpr std::uint32_t kMaxSuspendRounds = 1024U; // bounded backoff: a suspended width always re-probes
    static constexpr double kLossMargin = 1.05;               // floored ms/token above plain by more than 5 % loses
    static constexpr std::uint32_t kLossStreak = 3U;          // losing evaluations in a row before a suspension

    static constexpr std::uint32_t kProvisionalProbeRounds = 8U; // inherited permission: own plain probe this soon
    static constexpr std::uint32_t kBlindFloorRounds = 512U;  // floored rounds with no own plain sample before a pause

    // Called once for a round whose price chose plain while the floor could draft. `samplable`: the round can give a
    // plain sample (no prompt rows, riders or windows). A probe is never requested in a round that cannot be sampled.
    // Without own plain samples the guard probes first, unless it inherited permission to floor: then it floors and
    // asks its first own probe within kProvisionalProbeRounds floored rounds. Traffic that never gives a plain sample
    // floors at most kBlindFloorRounds rounds in a row, then pauses the floor for kSuspendRounds (no strike).
    [[nodiscard]] Decision decide(bool samplable = true) noexcept {
        if (suspended_left_ != 0U) {
            --suspended_left_;
            ++suspended_rounds_;
            return Decision::suspended;
        }
        const std::uint32_t probe_after = plain_.samples >= kMinPlainSamples ? kPlainProbeRounds
                                          : permitted_                     ? kProvisionalProbeRounds
                                                                           : 0U;
        if (samplable && floored_since_plain_ >= probe_after) {
            ++probe_rounds_;
            return Decision::plain_probe;
        }
        if (floored_since_plain_ >= kBlindFloorRounds) {
            floored_since_plain_ = 0U;
            suspended_left_ = kSuspendRounds - 1U;
            ++suspended_rounds_;
            ++blind_pauses_;
            return Decision::suspended;
        }
        ++floored_rounds_;
        ++floored_since_plain_;
        return Decision::floor;
    }

    // `after_draft`: the previous round drafted, so this plain round still pays its successor draft (not a sample).
    void observe_plain(double ms, double tokens, bool after_draft = false) noexcept {
        if (after_draft) {
            ++dropped_plain_;
            return;
        }
        if (plain_.add(ms, tokens)) floored_since_plain_ = 0U;
    }

    // Returns true when this sample suspended the floor. One slow round near parity does not suspend: the EMA and
    // the round itself must both lose (above plain x kLossMargin) for kLossStreak samples in a row; a slow round
    // lifts the EMA for a few samples but the rounds after it do not lose, so the streak restarts.
    bool observe_floor(double ms, double tokens) noexcept {
        if (!floor_.add(ms, tokens) || floor_.samples < kMinFloorSamples || plain_.samples < kMinPlainSamples)
            return false;
        const double limit = plain_.ms_per_token * kLossMargin;
        if (floor_.ms_per_token <= limit) {
            strikes_ = 0U;
            losing_ = 0U;
            return false;
        }
        if (ms / tokens <= limit) {
            losing_ = 0U;
            return false;
        }
        if (++losing_ < kLossStreak) return false;
        losing_ = 0U;
        suspended_left_ = std::min(kMaxSuspendRounds, kSuspendRounds << std::min(strikes_, 4U));
        strikes_ = std::min(strikes_ + 1U, 31U);
        ++suspensions_;
        floor_ = {};  // the re-probe after the suspension measures the floor afresh
        return true;
    }

    // A key seen for the first time inherits only PERMISSION to floor from a priced neighbour that is not suspended:
    // ms per committed token depends strongly on the width, so no rate and no sample count is copied; loss is judged
    // on own samples only. A running suspension (and its strikes) carries over only between widths within 2x.
    void inherit(const SpeculationFloorGuard& nearest, std::uint32_t nearest_width, std::uint32_t width) noexcept {
        const auto lo = std::min(nearest_width, width), hi = std::max(nearest_width, width);
        const bool close = hi <= 2U * std::uint64_t{lo};
        if (close) {
            suspended_left_ = nearest.suspended_left_;
            strikes_ = nearest.strikes_;
        }
        permitted_ = nearest.suspended_left_ == 0U;
        inherited_ = true;
    }

    [[nodiscard]] double plain_ms_per_token() const noexcept { return plain_.ms_per_token; }
    [[nodiscard]] double floor_ms_per_token() const noexcept { return floor_.ms_per_token; }
    [[nodiscard]] std::uint32_t plain_samples() const noexcept { return plain_.samples; }
    [[nodiscard]] std::uint32_t floor_samples() const noexcept { return floor_.samples; }
    [[nodiscard]] bool suspended() const noexcept { return suspended_left_ != 0U; }
    [[nodiscard]] std::uint64_t floored_rounds() const noexcept { return floored_rounds_; }
    [[nodiscard]] std::uint64_t probe_rounds() const noexcept { return probe_rounds_; }
    [[nodiscard]] std::uint64_t suspended_rounds() const noexcept { return suspended_rounds_; }
    [[nodiscard]] std::uint64_t suspensions() const noexcept { return suspensions_; }
    [[nodiscard]] std::uint64_t dropped_plain() const noexcept { return dropped_plain_; }
    [[nodiscard]] bool inherited() const noexcept { return inherited_; }
    [[nodiscard]] bool permitted() const noexcept { return permitted_; }
    [[nodiscard]] std::uint64_t blind_pauses() const noexcept { return blind_pauses_; }

private:
    struct Rate {
        double ms_per_token = 0.0;
        std::uint32_t samples = 0U;
        bool add(double ms, double tokens) noexcept {
            if (!(ms > 0.0) || !(tokens > 0.0) || !(ms < 1.0e9)) return false;
            const double rate = ms / tokens;
            ms_per_token = samples == 0U ? rate : ms_per_token + 0.25 * (rate - ms_per_token);
            ++samples;
            return true;
        }
    };
    Rate plain_, floor_;
    std::uint32_t floored_since_plain_ = 0U, suspended_left_ = 0U, strikes_ = 0U, losing_ = 0U;
    std::uint64_t floored_rounds_ = 0U, probe_rounds_ = 0U, suspended_rounds_ = 0U, suspensions_ = 0U;
    std::uint64_t dropped_plain_ = 0U, blind_pauses_ = 0U;
    bool inherited_ = false, permitted_ = false;
};

// Key of a floor guard: the live width and the context band (spec::context_bin of the longest lane). Ordered by
// width first so the receipt's key count reads as widths x bands.
struct SpeculationFloorKey {
    std::uint32_t width = 0U;
    std::uint32_t band = 0U;
    friend constexpr bool operator<(const SpeculationFloorKey& a, const SpeculationFloorKey& b) noexcept {
        return a.width != b.width ? a.width < b.width : a.band < b.band;
    }
};

// The guard of `key`; a new key inherits from the nearest key that has own plain samples (nearest band first, then
// nearest width, the narrower on a tie). Without such a neighbour it starts empty (its first samplable rounds probe).
// An inherited key has no own plain samples, so it is never a source itself until it has them (no key-to-key chain).
template <class Map>
[[nodiscard]] SpeculationFloorGuard& speculation_floor_guard(Map& guards, SpeculationFloorKey key) {
    const auto [slot, inserted] = guards.try_emplace(key);
    if (!inserted) return slot->second;
    const SpeculationFloorGuard* nearest = nullptr;
    std::uint32_t nearest_width = 0U;
    std::uint64_t best = ~std::uint64_t{0};
    for (const auto& [other, guard] : guards) {
        if (&guard == &slot->second || guard.plain_samples() < SpeculationFloorGuard::kMinPlainSamples) continue;
        const auto band = other.band > key.band ? other.band - key.band : key.band - other.band;
        const auto width = other.width > key.width ? other.width - key.width : key.width - other.width;
        const auto distance = (std::uint64_t{band} << 33U) | (std::uint64_t{width} << 1U) | (other.width > key.width ? 1U : 0U);
        if (distance < best) {
            best = distance;
            nearest = &guard;
            nearest_width = other.width;
        }
    }
    if (nearest) slot->second.inherit(*nearest, nearest_width, key.width);
    return slot->second;
}

[[nodiscard]] constexpr const char* floor_decision_reason(SpeculationFloorGuard::Decision decision) noexcept {
    switch (decision) {
        case SpeculationFloorGuard::Decision::floor: return "spec-floor";
        case SpeculationFloorGuard::Decision::plain_probe: return "floor-plain-probe";
        case SpeculationFloorGuard::Decision::suspended: return "floor-suspended";
    }
    return "spec-floor";
}

// FAST/TURBO fixed cohort plan (an empty qualified-schedule table: one target
// row per lane at every width above one). The engine binds the default per backend (CohortConfig::fixed_cohort_plan);
// STRIX_SERVE_FIXED_COHORT_PLAN=1/0 overrides the binding for every engine.
[[nodiscard]] inline bool fixed_cohort_plan_requested(bool engine_default = false) {
    return envcfg::flag("STRIX_SERVE_FIXED_COHORT_PLAN", engine_default, EnvFlagMatch::exact);
}

// Startup round prices: every arm (plain and each draft depth) keeps its best
// warm round, so both sides of the plain/draft comparison use one statistic.
[[nodiscard]] constexpr bool keeps_round_price(double sample_ms, double kept_ms) noexcept {
    return sample_ms < kept_ms;
}

}  // namespace strix::serve
