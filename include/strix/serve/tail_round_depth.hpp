#pragma once

// Tail rounds of the fixed served depth (FixedServeDepth, fixed_kv_cohort.hpp). Host only, model agnostic.
//
// The fixed rule offers every live lane K drafts. While the live lanes fill the physical verify round
// (width x (K + 1) == physical rows) that is the steady shape. When lanes leave, the fixed rule keeps K on
// every survivor whatever its own acceptance: a 2-lane round at K = 7 verifies 16 rows for ~6 tokens.
// A tail round instead drafts ONE depth D (1 <= D <= the fixed cap) on all its lanes, the one that maximizes
// expected emitted tokens per measured round millisecond:
//   tokens(D) = sum over lanes of 1 + sum_{d < min(D, room)} prod_{j <= d} a_j     (a_j: the lane's own
//               conditional acceptance at draft position j, from its verified tried/kept counts)
//   ms(D)     = the round wall of D's verify pass rows, measured on this device (never compiled in):
//               the live wall of that (width, pass rows) shape in this run when it has run, else the startup
//               round-work quote of the width (same pass rows) scaled by live / startup of a shape of the
//               same width that has run. A shape with neither is not a candidate.
// The fixed K is always the incumbent: with no price for it, or no cheaper rate, the round keeps K. The
// depth is uniform over the round, so the draft replays stay on (lane rung, depth) keys.
// Scheduling only: greedy verify keeps the target's ids for every depth; an engine whose verify arithmetic
// depends on the row count (TURBO width-dependent kinds) can change bits, so EXACT never runs it
// (FixedServeDepth::applies excludes the EXACT schedule). Rounds with a sampled lane keep K (the depth would change
// how the sampler's draws are consumed). Switch: STRIX_SERVE_TAIL_DEPTH=0 keeps K.

#include "strix/env_flags.hpp"
#include "strix/serve/proposal_depth.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::serve {

[[nodiscard]] inline bool tail_round_depth_enabled() {
    static const bool on = envcfg::flag("STRIX_SERVE_TAIL_DEPTH", true, EnvFlagMatch::exact);
    return on;
}

// A fixed round is a tail round when its fixed shape no longer fills the physical verify round.
[[nodiscard]] constexpr bool tail_round(std::uint32_t width, std::uint32_t fixed_depth, std::uint32_t physical) noexcept {
    return width > 1U && static_cast<std::uint64_t>(width) * (std::uint64_t{fixed_depth} + 1U) < physical;
}

// Live walls of clean fixed rounds by (width, verify pass rows): mean of the first samples, then an EMA. Each
// round also records which pass its raw rows ran as (the backend's padding, learned where no quote names it).
class TailRoundPrices {
public:
    static constexpr std::uint32_t min_samples = 2U;
    static constexpr double ema = 0.25;

    void observe(std::uint32_t width, std::uint32_t raw, std::uint32_t rows, double ms) {
        if (width < 2U || raw < width || rows < raw || !(ms > 0.0)) return;
        auto pad = std::ranges::find_if(pads_, [&](const Pad& p) { return p.width == width && p.raw == raw; });
        if (pad == pads_.end()) pads_.push_back({width, raw, rows});
        else pad->rows = rows;
        auto it = std::ranges::find_if(entries_, [&](const Entry& e) { return e.width == width && e.rows == rows; });
        if (it == entries_.end()) {
            entries_.push_back({width, rows, ms, 1U});
            return;
        }
        ++it->samples;
        it->ms = it->samples <= 4U ? it->ms + (ms - it->ms) / static_cast<double>(it->samples)
                                   : it->ms + ema * (ms - it->ms);
    }
    // The pass `raw` rows ran as in this run, 0 when not seen.
    [[nodiscard]] std::uint32_t padded(std::uint32_t width, std::uint32_t raw) const noexcept {
        for (const auto& p : pads_)
            if (p.width == width && p.raw == raw) return p.rows;
        return 0U;
    }
    // The live wall of the shape, 0 while it has fewer than min_samples clean rounds.
    [[nodiscard]] double ms(std::uint32_t width, std::uint32_t rows) const noexcept {
        for (const auto& e : entries_)
            if (e.width == width && e.rows == rows) return e.samples >= min_samples ? e.ms : 0.0;
        return 0.0;
    }

private:
    struct Entry {
        std::uint32_t width, rows;
        double ms;
        std::uint32_t samples;
    };
    struct Pad {
        std::uint32_t width, raw, rows;
    };
    std::vector<Entry> entries_;
    std::vector<Pad> pads_;
};

// One startup round-work quote of the round's width: its verify pass rows and steady cycle wall.
struct TailQuote {
    std::uint32_t rows = 0;
    double ms = 0.0;
};

// Prices one width's candidate shapes. `quotes` are the width's startup quotes (any order; empty when the
// width was not calibrated).
struct TailRoundPricer {
    const TailRoundPrices* live = nullptr;
    std::span<const TailQuote> quotes{};
    std::uint32_t width = 0;

    // The verify pass rows of `raw` rows: the smallest quoted pass that holds them (the backend's padding
    // as measured at startup), else the pass those rows ran as in this run, else the raw rows.
    [[nodiscard]] std::uint32_t pass_rows(std::uint32_t raw) const noexcept {
        std::uint32_t best = 0U;
        for (const auto& q : quotes)
            if (q.rows >= raw && (best == 0U || q.rows < best)) best = q.rows;
        if (best != 0U) return best;
        const auto seen = live ? live->padded(width, raw) : 0U;
        return seen != 0U ? seen : raw;
    }
    // The startup wall of a pass: the dearest quote of exactly those rows (it carries the most draft work).
    [[nodiscard]] double startup_ms(std::uint32_t rows) const noexcept {
        double dearest = 0.0;
        for (const auto& q : quotes)
            if (q.rows == rows) dearest = std::max(dearest, q.ms);
        return dearest;
    }
    // live / startup of the widest pass of this width that has both; 1 when none has run.
    [[nodiscard]] double anchor() const noexcept {
        std::uint32_t rows = 0U;
        double scale = 1.0;
        for (const auto& q : quotes) {
            const double seen = live ? live->ms(width, q.rows) : 0.0;
            const double quoted = startup_ms(q.rows);
            if (seen > 0.0 && quoted > 0.0 && q.rows > rows) rows = q.rows, scale = seen / quoted;
        }
        return scale;
    }
    // Priced wall of a round of `raw` rows, 0 when unpriced.
    [[nodiscard]] double ms(std::uint32_t raw, double scale) const noexcept {
        const auto rows = pass_rows(raw);
        if (const double seen = live ? live->ms(width, rows) : 0.0; seen > 0.0) return seen;
        const double quoted = startup_ms(rows);
        return quoted > 0.0 ? quoted * scale : 0.0;
    }
};

struct TailRoundChoice {
    std::uint32_t depth = 0;   // the chosen uniform depth (0: the rule did not run, the rooms are unchanged)
    std::uint32_t rows = 0;    // verify pass rows of the chosen shape
    double tokens = 0.0;       // expected emitted tokens of the chosen shape
    double ms = 0.0;           // priced wall of the chosen shape
    double incumbent_ms = 0.0; // priced wall of the incumbent
    std::uint32_t incumbent = 0; // the deepest admissible depth (the fixed cap within the lanes' rooms)
};

// Choose the round's uniform depth in [1, cap]. Rooms are each lane's structural limit (0: the lane drafts
// nothing this round). The deepest admissible depth is the incumbent; a shallower depth must price a strictly
// higher rate. Returns depth 0 (rooms unchanged) when no lane can draft or the incumbent is unpriced.
[[nodiscard]] inline TailRoundChoice choose_tail_round_depth(std::span<const std::uint32_t> rooms,
                                                             std::span<const ProposalDepthLane> lanes,
                                                             std::uint32_t cap, const TailRoundPricer& price,
                                                             double prior, double weight) noexcept {
    TailRoundChoice best;
    if (rooms.size() != lanes.size() || cap == 0U) return best;
    std::uint32_t deepest = 0U;
    for (const auto room : rooms) deepest = std::max(deepest, std::min(room, cap));
    if (deepest == 0U) return best;
    weight = std::max(1.0, weight);
    const double scale = price.anchor();
    double best_rate = 0.0;
    for (std::uint32_t depth = deepest; depth >= 1U; --depth) {
        double tokens = 0.0;
        std::uint32_t raw = 0U;
        for (std::size_t k = 0; k < rooms.size(); ++k) {
            const auto d = std::min(rooms[k], depth);
            double reach = 1.0;
            tokens += 1.0;
            for (std::uint32_t j = 0; j < d; ++j) {
                reach *= proposal_depth_acceptance(lanes[k], j, prior, weight);
                tokens += reach;
            }
            raw += 1U + d;
        }
        const double ms = price.ms(raw, scale);
        if (depth == deepest) {
            if (!(ms > 0.0)) return {};
            best = {depth, price.pass_rows(raw), tokens, ms, ms, depth};
            best_rate = tokens / ms;
            continue;
        }
        if (ms > 0.0 && tokens / ms > best_rate) {
            best_rate = tokens / ms;
            best = {depth, price.pass_rows(raw), tokens, ms, best.incumbent_ms, best.incumbent};
        }
    }
    return best;
}

}  // namespace strix::serve
