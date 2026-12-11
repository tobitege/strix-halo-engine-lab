#pragma once

// Round class price: the depth a post-draft priced cohort round drafts, chosen BEFORE the drafter runs.
//
// A cohort round whose verify rows are bought after drafting (the RowPlanner over the drafted windows) used to draft
// every lane to its structural room and then verify a prefix of it: at C8 with a 32-row budget the lanes drafted three
// tokens and verified one in most prose rounds (the draft phase costs the round's deepest lane, about one drafter step
// per depth), and the linear row fit bought three-row windows that the pass rounds up to four-row owners (24 useful
// rows in a 32-row pass). This pricer instead picks one depth class per round from
//   - each lane's own accepted-prefix history (tried / kept per depth; an unobserved deeper depth uses the lane's own
//     first-draft rate, so a lane that rejects its first draft prices every deeper row low), and
//   - the measured wall of whole rounds of that class at this live width and context band (draft, verify, commit),
// and the decoder drafts min(room, class) per lane and verifies every drafted row.
//
// Classes are the window depths whose rows (anchor + drafts) fill a power-of-two owner (1, 3, 7, ...) plus the room
// cap itself: a depth between two classes pays the larger owner. The shallowest class is the incumbent and measures
// itself. A deeper class without a quote is measured once per (width, band), and only when the lanes' estimate wins
// even at `probe_ratio` times the quoted class's wall and every lane has first-draft samples: there are no periodic
// re-probes. A quote of another context band transfers by the ratio of a class quoted in both bands.
//
// The first round of a shape at a (width, band, class) carries one-off costs (first launch of that row shape, cold
// buffers): served C8 code measured the 32-row class at 142 ms on its probe and 123-131 ms on every later round, and
// the 16-row class at 81 ms then 63-69 ms. A quote is therefore the lower of its first two rounds before it follows the
// EWMA, and a deeper class quoted from that single cold round is measured once more when it would win at the cold
// excess (kRoundClassColdRatio) below its quote: one cold probe no longer prices a class out.
//
// Scheduling only: greedy verify keeps the target's tokens at every depth, so ids do not depend on the choice.
// STRIX_SERVE_ROUND_CLASS_PRICE=0 restores drafting to the structural room with post-draft row buying.

#include "strix/lever.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace strix::serve {

inline constexpr lever::Decl round_class_price_lever{
    "serve-round-class-price", "STRIX_SERVE_ROUND_CLASS_PRICE", lever::Exactness::bitwise, true, {}, {},
    "post-draft priced cohort rounds draft only the depth class priced from lane acceptance and measured round walls; "
    "the HIP MTP cohort's FAST/TURBO priced budget becomes the joint rows (docs/toggles.md)"};

[[nodiscard]] inline bool round_class_price_enabled() {
    static const bool on = lever::select(round_class_price_lever, {}).on;
    return on;
}

// An unquoted next class (twice the rows per lane of the quoted one) is assumed to cost this many times the quoted
// class's round before its first measurement: between one shared weight pass (1x) and two (2x), nearer two because
// per-row work (expert union, recurrent steps, head rows, one more drafter step per depth) grows with the rows.
inline constexpr double kRoundClassProbeRatio = 1.75;
// First-draft observations every lane needs before a deeper class may be measured (no probe on the prior alone).
inline constexpr double kRoundClassProbeSamples = 2.0;
// Largest measured excess of a shape's first round over its later rounds (served C8: 81/67 ms at 16 rows, 142-147/127
// ms at 32 rows): a class quoted from one round is re-measured only when it would win within this factor.
inline constexpr double kRoundClassColdRatio = 1.2;

struct RoundClassLane {
    std::span<const double> tried;  // tried[d]: verified drafts at depth d (0 = first draft)
    std::span<const double> kept;   // kept[d]: of those, accepted
    std::uint32_t room = 0;         // structural draft room of this round
};

// Expected committed ids of one lane drafting min(room, depth): the anchor plus the accepted prefix.
[[nodiscard]] inline double round_class_lane_tokens(const RoundClassLane& lane, std::uint32_t depth, double prior,
                                                    double weight) noexcept {
    const auto rate = [&](std::size_t d, double anchor) {
        const double tried = d < lane.tried.size() ? lane.tried[d] : 0.0;
        const double kept = d < lane.kept.size() ? std::min(lane.kept[d], tried) : 0.0;
        return std::clamp((kept + weight * anchor) / (tried + weight), 0.0, 1.0);
    };
    const double first = rate(0U, std::clamp(prior, 0.0, 1.0));
    double value = 1.0, tokens = 1.0;
    const auto rows = std::min(lane.room, depth);
    for (std::uint32_t d = 0; d < rows; ++d) {
        value *= d == 0U ? first : rate(d, first);
        tokens += value;
    }
    return tokens;
}

// Depth classes up to `cap`: 1, 3, 7, ... (power-of-two windows) and the cap itself.
[[nodiscard]] inline std::vector<std::uint32_t> round_class_depths(std::uint32_t cap) {
    std::vector<std::uint32_t> depths;
    for (std::uint32_t rows = 2U; rows - 1U < cap; rows *= 2U) depths.push_back(rows - 1U);
    if (cap != 0U) depths.push_back(cap);
    return depths;
}

class RoundClassPrices {
public:
    struct Choice {
        std::uint32_t depth = 0;   // the class drafted this round (0 = no class: cap 0)
        bool probe = false;        // first measurement of this class at this width and band
        double ms = 0.0;           // quoted round wall (0 = measuring the incumbent class)
        double tokens = 0.0;       // expected committed ids
        const char* reason = "";   // class-measure | class-probe | class-priced
    };

    [[nodiscard]] Choice choose(std::uint32_t width, std::size_t band, std::span<const RoundClassLane> lanes,
                                double prior, double weight, double probe_ratio = kRoundClassProbeRatio) {
        std::uint32_t cap = 0U;
        for (const auto& lane : lanes) cap = std::max(cap, lane.room);
        const auto depths = round_class_depths(cap);
        if (depths.empty()) return {};
        const auto tokens = [&](std::uint32_t depth) {
            double sum = 0.0;
            for (const auto& lane : lanes) sum += round_class_lane_tokens(lane, depth, prior, weight);
            return sum;
        };
        const auto first = quote(width, band, depths.front());
        if (!(first > 0.0)) return {depths.front(), false, 0.0, tokens(depths.front()), "class-measure"};
        Choice best{depths.front(), false, first, tokens(depths.front()), "class-priced"};
        std::size_t deepest = 0U;
        for (std::size_t i = 1U; i < depths.size(); ++i) {
            const double ms = quote(width, band, depths[i]);
            if (!(ms > 0.0)) break;  // classes are measured in order: nothing deeper is quoted either
            deepest = i;
            const double t = tokens(depths[i]);
            if (t * best.ms > best.tokens * ms) best = {depths[i], false, ms, t, "class-priced"};
        }
        const bool sampled = std::ranges::all_of(lanes, [](const RoundClassLane& lane) {
            return !lane.tried.empty() && lane.tried.front() >= kRoundClassProbeSamples;
        });
        // A deeper class quoted from its one (cold) round that loses, but would win at kRoundClassColdRatio below its
        // quote: measure it once more (its quote becomes the lower of the two rounds).
        for (std::size_t i = 1U; sampled && i <= deepest; ++i) {
            const Key key{width, band, depths[i]};
            const auto own = quotes_.find(key);
            if (depths[i] == best.depth || own == quotes_.end() || own->second.samples != 1U || confirmed_.contains(key))
                continue;
            const double t = tokens(depths[i]);
            if (kRoundClassColdRatio * t * best.ms > best.tokens * own->second.ms) {
                confirmed_.insert(key);
                return {depths[i], true, own->second.ms, t, "class-confirm"};
            }
        }
        const auto next = deepest + 1U;
        if (next < depths.size() && !probed_.contains({width, band, depths[next]}) && sampled) {
            const double bound = probe_ratio * quote(width, band, depths[deepest]);
            const double t = tokens(depths[next]);
            if (t * best.ms > best.tokens * bound) {
                probed_.insert({width, band, depths[next]});
                return {depths[next], true, bound, t, "class-probe"};
            }
        }
        return best;
    }

    // A probe or confirmation round that could not be priced (a graph capture round): its class may be measured again.
    void unprobe(std::uint32_t width, std::size_t band, std::uint32_t depth) {
        probed_.erase({width, band, depth});
        confirmed_.erase({width, band, depth});
    }

    // One whole round of `depth` at this width and band (draft + verify + commit wall, ms).
    void observe(std::uint32_t width, std::size_t band, std::uint32_t depth, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms) || depth == 0U) return;
        auto& quote = quotes_[{width, band, depth}];
        if (quote.samples == 0U) {
            quote = {ms, 1U};
        } else if (quote.samples == 1U) {
            // the first round of a shape is cold: the quote is the lower of the first two
            quote = {std::min(quote.ms, ms), 2U};
        } else if (ms <= kOutlier * quote.ms) {
            // a round far above its class (a page-migration or eviction stall) is not a price of the shape
            quote.ms += 0.25 * (ms - quote.ms);
        }
    }

    // The class's wall at this width and band: its own quote, else another band's quote scaled by a class quoted in
    // both bands (nearest band first, lower first); 0 = unquoted.
    [[nodiscard]] double quote(std::uint32_t width, std::size_t band, std::uint32_t depth) const {
        if (const auto own = quotes_.find({width, band, depth}); own != quotes_.end()) return own->second.ms;
        for (std::size_t distance = 1U; distance <= kMaxBandDistance; ++distance) {
            for (const bool lower : {true, false}) {
                if (lower && distance > band) continue;
                const auto other = lower ? band - distance : band + distance;
                const auto there = quotes_.find({width, other, depth});
                if (there == quotes_.end()) continue;
                // the reference: any class quoted both here and there
                for (auto it = quotes_.lower_bound({width, band, 0U});
                     it != quotes_.end() && std::get<0>(it->first) == width && std::get<1>(it->first) == band; ++it) {
                    const auto ref = quotes_.find({width, other, std::get<2>(it->first)});
                    if (ref != quotes_.end() && ref->second.ms > 0.0)
                        return there->second.ms * it->second.ms / ref->second.ms;
                }
            }
        }
        return 0.0;
    }

private:
    using Key = std::tuple<std::uint32_t, std::size_t, std::uint32_t>;  // width, context band, depth
    static constexpr double kOutlier = 4.0;
    static constexpr std::size_t kMaxBandDistance = 8U;
    struct Quote {
        double ms = 0.0;
        std::uint32_t samples = 0U;  // rounds observed (2 = the cold first round settled)
    };
    std::map<Key, Quote> quotes_;
    std::set<Key> probed_, confirmed_;
};

}  // namespace strix::serve
