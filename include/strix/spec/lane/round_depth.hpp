#pragma once

#include "strix/spec/draft/fixed_depth.hpp"

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <map>
#include <span>
#include <vector>

namespace strix::spec {

inline constexpr std::size_t kAdaptiveDraftMinLanes = 8U;

// A logical depth buys a row in every live window. The physical limit
// applies to each whole window when the target stages several passes.
[[nodiscard]] constexpr std::uint32_t round_depth_limit(std::uint32_t width, std::uint32_t logical_rows,
                                                        std::uint32_t physical_rows) noexcept {
    if (width == 0U || logical_rows < width || physical_rows < 2U) return 0U;
    return std::min(logical_rows / width - 1U, physical_rows - 1U);
}

// One live width and context band. Each shape measures the whole cycle,
// including any extra target passes, draft catch-up and prefix commit.
class RoundDepth {
public:
    // Some resident targets can replay only particular physical widths.
    explicit RoundDepth(std::span<const std::uint32_t> drafts) {
        add(0U);
        for (const auto depth : drafts) add(depth);
        std::ranges::sort(arms_, {}, &Arm::depth);
    }

    RoundDepth(std::uint32_t cap, std::uint32_t one_pass) {
        add(0U);
        for (std::uint32_t k = 1U; k < cap; k *= 2U) {
            add(k);
            if (k > cap / 2U) break;
        }
        add(std::min(one_pass, cap));
        add(cap);
        if (const auto fixed = draft::fixed_depth(); fixed != 0U && fixed < cap) add(fixed);
        std::ranges::sort(arms_, {}, &Arm::depth);
    }

    struct Choice {
        std::uint32_t depth;
        bool probe = false;
        double ms = 0.0;
        double gain = 0.0;
    };

    [[nodiscard]] Choice choose(bool probe, double min_gain = 1.0,
                                std::uint32_t cap = std::numeric_limits<std::uint32_t>::max(),
                                bool reprobe = true) const {
        if (const auto fixed = draft::forced_fixed_depth(); fixed != 0U) {
            // Forced fixed-K rounds: the deepest arm within K and the cap. Priced: K is one arm of the price below.
            const auto within = std::ranges::upper_bound(arms_, std::min(fixed, cap), {}, &Arm::depth);
            const auto& arm = *std::prev(within);  // arms_ always holds depth 0
            return {arm.depth, false, arm.ms, 0.0};
        }
        const auto end = std::ranges::upper_bound(arms_, cap, {}, &Arm::depth);
        const Arm* best = &arms_.front();
        for (auto it = arms_.begin(); it != end; ++it) {
            const auto& arm = *it;
            if (arm.ms == 0.0) {
                if (probe) return {arm.depth, true};
                continue;
            }
            if (best->ms == 0.0 || (1.0 + arm.accepted) * best->ms > (1.0 + best->accepted) * arm.ms)
                best = &arm;
        }
        if (probe && reprobe && observations_ != 0U && observations_ % kReprobeRounds == 0U) {
            const auto count = static_cast<std::size_t>(end - arms_.begin());
            return {arms_[(observations_ / kReprobeRounds - 1U) % count].depth, true};
        }
        const auto plain = arms_.front().ms;
        const double gain = best->ms > 0.0 ? (1.0 + best->accepted) * plain / best->ms : 0.0;
        return gain >= min_gain ? Choice{best->depth, false, best->ms, gain} : Choice{0U, false, plain, 1.0};
    }

    // A calibration run measures each shape once and reuses the result for
    // this regime. Live periodic probes are unnecessary for offline receipts.
    [[nodiscard]] Choice choose_cached(bool probe) {
        if (settled_) return *settled_;
        const auto choice = choose(probe, 1.0, std::numeric_limits<std::uint32_t>::max(), false);
        if (probe && !choice.probe) settled_ = choice;
        return choice;
    }

    [[nodiscard]] bool settled() const noexcept { return settled_.has_value(); }

    void observe(std::uint32_t depth, double accepted_per_lane, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        auto& arm = *std::ranges::find(arms_, depth, &Arm::depth);
        const double weight = arm.ms > 0.0 ? 0.25 : 1.0;
        arm.ms += weight * (ms - arm.ms);
        arm.accepted += weight * (accepted_per_lane - arm.accepted);
        ++observations_;
    }

private:
    struct Arm {
        std::uint32_t depth;
        double ms = 0.0;
        double accepted = 0.0;
    };
    void add(std::uint32_t depth) {
        if (std::ranges::find(arms_, depth, &Arm::depth) == arms_.end()) arms_.push_back({depth});
    }

    static constexpr std::uint32_t kReprobeRounds = 32U;
    std::vector<Arm> arms_;
    std::uint64_t observations_ = 0U;
    std::optional<Choice> settled_;
};

// One live width and context band. The plain reference is shared across
// token grants. Drafted quotes also require the same requested work shape.
class MeasuredRoundDepth {
public:
    struct Shape {
        std::uint32_t depth = 0, draft_lanes = 0, draft_rows = 0;
        auto operator<=>(const Shape&) const = default;
    };
    struct Candidate {
        Shape shape;
        double expected = 0.0;
        std::uint32_t verify_passes = 1U;
        std::uint32_t verify_rows = 0U;  // physical rows across the planned passes
    };
    struct Choice {
        Shape shape;
        bool probe = false;
        double ms = 0.0, expected = 0.0, gain = 1.0;
        bool probe_price_limited = false;
    };

    [[nodiscard]] double plain_ms() const { return plain_ms_; }
    [[nodiscard]] bool has_draft_prices() const { return !drafts_.empty(); }

    [[nodiscard]] Choice choose(std::uint32_t width, std::span<const Candidate> candidates, bool probe) const {
        const double anchors = static_cast<double>(width);
        Choice best{{}, false, plain_ms_, anchors};
        if (const auto fixed = draft::forced_fixed_depth(); fixed != 0U) {
            // Forced fixed-K rounds: the deepest offered shape within K. Priced: the caller offers K, priced below.
            const Candidate* pick = nullptr;
            for (const auto& candidate : candidates)
                if (candidate.shape.depth <= fixed && (!pick || candidate.shape.depth > pick->shape.depth))
                    pick = &candidate;
            if (!pick || pick->shape.depth == 0U) return best;
            const auto price = drafts_.find(pick->shape);
            return {pick->shape, false, price == drafts_.end() ? 0.0 : price->second.ms, pick->expected, 0.0};
        }
        if (plain_ms_ == 0.0) return best;
        // Use the cheapest full-width geometry as a price for trying more
        // work at the same width. Partial-width grants need their own quote.
        // A full-width shape without its own quote (a depth between the
        // quoted ones, or a prefix trimmed by lane acceptance) is priced at
        // the cheapest quoted full-width shape that covers it: no shallower,
        // no fewer rows. Its round then records its own quote. Partial-width
        // shapes still need their own quote, and a probing round keeps the
        // incumbent probe at the first-layer price.
        const auto first_layer = drafts_.find({1U, width, width});
        for (const auto& candidate : candidates) {
            auto price = drafts_.find(candidate.shape);
            if (price == drafts_.end() && !probe && candidate.shape.draft_lanes == width)
                price = covering_quote(candidate.shape);
            if (price == drafts_.end()) {
                if (!probe) continue;
                const double trial_ms = first_layer != drafts_.end() && candidate.shape.draft_lanes == width
                    ? first_layer->second.ms : 0.0;
                if (trial_ms != 0.0 && !wins(width, trial_ms, candidate.expected)) {
                    best.probe_price_limited = true;
                    continue;
                }
                return {candidate.shape, true, trial_ms, candidate.expected, 0.0};
            }
            const auto& measured = price->second;
            if (measured.draft_ms >= plain_ms_) continue;
            // Current lane histories can discount the yield measured for
            // this shape. They cannot promise more than it has committed.
            const double expected = std::min(candidate.expected, measured.committed);
            const double gain = plain_ms_ * expected / (anchors * measured.ms);
            if (gain > best.gain)
                best = {candidate.shape, false, measured.ms, expected, gain, best.probe_price_limited};
        }
        return best;
    }

    [[nodiscard]] bool wins(std::uint32_t width, double ms, double committed) const {
        return plain_ms_ > 0.0 && ms > 0.0 && plain_ms_ * committed > static_cast<double>(width) * ms;
    }

    void observe(const Shape& shape, double ms, double committed, double draft_ms = 0.0) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        if (shape.depth == 0U) {
            update(plain_ms_, ms);
            return;
        }
        auto& price = drafts_[shape];
        update(price.committed, committed);
        update(price.ms, ms);
        if (draft_ms > 0.0 && draft_ms <= ms) update(price.draft_ms, draft_ms);
    }

private:
    struct Price {
        double ms = 0.0, committed = 0.0, draft_ms = 0.0;
    };
    static void update(double& estimate, double sample) {
        estimate += (estimate > 0.0 ? 0.25 : 1.0) * (sample - estimate);
    }
    [[nodiscard]] std::map<Shape, Price>::const_iterator covering_quote(const Shape& shape) const {
        auto best = drafts_.end();
        for (auto it = drafts_.begin(); it != drafts_.end(); ++it) {
            const auto& quoted = it->first;
            if (quoted.draft_lanes != shape.draft_lanes || quoted.depth < shape.depth ||
                quoted.draft_rows < shape.draft_rows || !(it->second.ms > 0.0) ||
                it->second.draft_ms >= plain_ms_)
                continue;
            if (best == drafts_.end() || it->second.ms < best->second.ms) best = it;
        }
        return best;
    }
    double plain_ms_ = 0.0;
    std::map<Shape, Price> drafts_;
};

// Pace cold shapes on the eligible decode rounds of this width.
class RoundProbeBackoff {
public:
    [[nodiscard]] bool ready() const { return step_ >= next_; }
    void advance() { ++step_; }
    void start() { next_ = step_ + spacing_; }
    void lost() {
        spacing_ = std::min(2U * spacing_, 128U);
        start();
    }
    void won() {
        spacing_ = kInitialSpacing;
        start();
    }

private:
    static constexpr unsigned kInitialSpacing = 8U;
    unsigned spacing_ = kInitialSpacing;
    std::uint64_t step_ = 0U, next_ = 0U;
};

struct MeasuredRoundWidth {
    std::map<std::size_t, MeasuredRoundDepth> contexts;
    RoundProbeBackoff probes;
    // A valid observation can close probing for the width across all request
    // shapes and context bands. Previously profitable shapes keep their own quote.
    bool draft_phase_limited = false;

    [[nodiscard]] bool probe_ready() const { return !draft_phase_limited && probes.ready(); }

    void observe(MeasuredRoundDepth& depth, std::uint32_t width, const MeasuredRoundDepth::Choice& choice,
                 double ms, double committed, double draft_ms, bool captured_verify) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        const bool phase_limit = choice.shape.depth != 0U && depth.plain_ms() > 0.0 &&
            draft_ms >= depth.plain_ms() && draft_ms <= ms;
        draft_phase_limited |= phase_limit;
        // The separately timed draft phase finished before verify's capture.
        if (captured_verify) return;
        if (choice.probe && depth.plain_ms() > 0.0) {
            if (!phase_limit && depth.wins(width, ms, committed)) probes.won();
            else probes.lost();
        }
        depth.observe(choice.shape, ms, committed, draft_ms);
    }
};

// Work counts and committed prefixes are independent of timing and can be
// combined in any order. Keep the published observations fixed throughout a
// busy period, while each request still adapts from its own accepted prefix.
class RoundWorkHistory {
public:
    struct Observation {
        std::uint64_t rounds = 0U, accepted = 0U;
        std::uint32_t verify_passes = 0U, verify_rows = 0U;

        void merge(const Observation& other) {
            rounds += other.rounds;
            accepted += other.accepted;
            verify_passes = std::max(verify_passes, other.verify_passes);
            verify_rows = std::max(verify_rows, other.verify_rows);
        }
    };

    [[nodiscard]] Observation quote(const MeasuredRoundDepth::Shape& shape) const {
        const auto found = published_.find(shape);
        return found == published_.end() ? Observation{} : found->second;
    }

    void observe(const MeasuredRoundDepth::Shape& shape, std::uint32_t accepted, std::uint32_t verify_passes,
                 std::uint32_t verify_rows = 0U) {
        pending_[shape].merge({1U, accepted, verify_passes, verify_rows});
    }

    void publish() {
        for (const auto& [shape, observation] : pending_) published_[shape].merge(observation);
        pending_.clear();
    }

    // A changed request distribution can retry a structurally viable shape
    // even after earlier acceptance has priced it out.
    [[nodiscard]] bool advance_probe() { return ++rounds_ % 32U == 0U; }

private:
    std::map<MeasuredRoundDepth::Shape, Observation> published_, pending_;
    std::uint64_t rounds_ = 0U;
};

}  // namespace strix::spec
