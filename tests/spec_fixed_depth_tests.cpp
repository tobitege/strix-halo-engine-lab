// Fixed-K draft rounds: the backend-neutral policy pieces (depth cap, chooser, planner, per-lane admission).
#include "strix/serve/proposal_depth.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void test_fixed_depth_k() {
    using strix::spec::draft::fixed_depth_k;
    using Caps = strix::spec::draft::FixedDepthCaps;
    expect(fixed_depth_k(0U, Caps{16U, 64U, 100U, 63U}) == 0U, "off drafts nothing extra");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 100U, 63U}) == 7U, "K=7");
    expect(fixed_depth_k(7U, Caps{8U, 64U, 100U, 63U}) == 7U, "an 8-row block holds K=7");
    expect(fixed_depth_k(7U, Caps{6U, 64U, 100U, 63U}) == 5U, "block cap");
    expect(fixed_depth_k(7U, Caps{16U, 4U, 100U, 63U}) == 3U, "verify rows cap");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 3U, 63U}) == 2U, "remaining tokens cap");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 1U, 63U}) == 0U, "last token is a plain step");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 100U, 4U}) == 4U, "chain cap");
    // The process switch is off unless the variable is set.
    if (!::strix::levers::raw("STRIX_SPEC_FIXED_DEPTH"))
        expect(strix::spec::draft::fixed_depth() == 0U, "fixed depth defaults off");
}

void test_round_work_fixed() {
    using C = strix::spec::MeasuredRoundDepth::Candidate;
    const strix::spec::RoundWorkHistory history;
    const strix::serve::CycleCost prior;  // 48 ms per pass + 7.5 ms per row
    // Low expected yield: the price keeps the plain round.
    const std::array candidates{C{{1U, 1U, 1U}, 1.05, 1U, 2U}, C{{4U, 1U, 4U}, 1.1, 1U, 5U},
                                C{{7U, 1U, 7U}, 1.1, 1U, 8U}, C{{8U, 1U, 8U}, 1.1, 1U, 9U}};
    const auto priced = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 0U);
    expect(priced.shape.depth == 0U, "priced round stays plain");
    const auto fixed = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 7U);
    expect(fixed.shape.depth == 7U && !fixed.probe && fixed.ms > 0.0, "fixed K=7 takes the 7-row shape");
    const auto three = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 3U);
    expect(three.shape.depth == 1U, "fixed K=3 takes the deepest offered shape within K");
    // Same answer when the regime has measured prices for other depths only.
    const std::array quotes{strix::serve::RoundWorkQuote{.depth = 4U, .verify_rows = 5U, .verify_passes = 1U, .ms = 70.0}};
    const strix::serve::MeasuredRoundWorkBand band{.plain_ms = 55.5, .drafts = quotes};
    const auto measured = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, &band, 7U);
    expect(measured.shape.depth == 0U, "a measured band without a K quote keeps its admission (no prior fallback)");
    const std::array quotes7{strix::serve::RoundWorkQuote{.depth = 7U, .verify_rows = 8U, .verify_passes = 1U, .ms = 63.0}};
    const strix::serve::MeasuredRoundWorkBand band7{.plain_ms = 29.0, .drafts = quotes7};
    const auto quoted = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, &band7, 7U);
    expect(quoted.shape.depth == 7U && quoted.ms > 62.0 && quoted.ms < 64.0, "fixed K takes its quoted band price");
}

void test_round_work_fixed_priced() {
    // STRIX_SPEC_FIXED_DEPTH_PRICED: the fixed shape competes on the incumbent price instead of being forced.
    using C = strix::spec::MeasuredRoundDepth::Candidate;
    using Q = strix::serve::RoundWorkQuote;
    const strix::spec::RoundWorkHistory history;
    const strix::serve::CycleCost prior;
    const std::array quotes{Q{.depth = 4U, .verify_rows = 5U, .verify_passes = 1U, .ms = 56.0},
                            Q{.depth = 7U, .verify_rows = 8U, .verify_passes = 1U, .ms = 63.0}};
    const strix::serve::MeasuredRoundWorkBand band{.plain_ms = 50.0, .drafts = quotes};
    // High-acceptance lane: 50*5.5/63 = 4.37 > 50*4.0/56 = 3.57, K=7 wins on price.
    const std::array high{C{{4U, 1U, 4U}, 4.0, 1U, 5U}, C{{7U, 1U, 7U}, 5.5, 1U, 8U}};
    const auto won = strix::serve::choose_round_work(history, prior, 1U, 1U, high, false, 0.0, &band, 7U, true);
    expect(won.shape.depth == 7U, "priced K=7 wins where its yield pays");
    // Low-acceptance lane: 50*3.1/63 = 2.46 < 50*2.9/56 = 2.59, the incumbent depth 4 stays.
    const std::array low{C{{4U, 1U, 4U}, 2.9, 1U, 5U}, C{{7U, 1U, 7U}, 3.1, 1U, 8U}};
    const auto kept = strix::serve::choose_round_work(history, prior, 1U, 1U, low, false, 0.0, &band, 7U, true);
    expect(kept.shape.depth == 4U, "priced K=7 loses to the incumbent depth where it does not pay");
    const auto forced = strix::serve::choose_round_work(history, prior, 1U, 1U, low, false, 0.0, &band, 7U, false);
    expect(forced.shape.depth == 7U, "forced K=7 (the measured -3.3 % cell) takes K whatever its price");
    // Below plain: neither shape pays (50*1.05 < 56), the priced fixed K keeps the plain round.
    const std::array none{C{{4U, 1U, 4U}, 1.05, 1U, 5U}, C{{7U, 1U, 7U}, 1.1, 1U, 8U}};
    expect(strix::serve::choose_round_work(history, prior, 1U, 1U, none, false, 0.0, &band, 7U, true).shape.depth == 0U,
           "priced K=7 keeps plain when no depth pays");
    // Equal inputs give the same choice whatever the call order (no hidden state): ids never depend on it.
    expect(strix::serve::choose_round_work(history, prior, 1U, 1U, high, false, 0.0, &band, 7U, true).shape == won.shape,
           "priced choice is a pure function of its inputs");
    if (!::strix::levers::raw("STRIX_SPEC_FIXED_DEPTH_PRICED"))
        expect(!strix::spec::draft::fixed_depth_priced(), "priced fixed depth defaults off");
}

void test_wide_route_arbiter() {
    // STRIX_SERVE_WIDE_ARBITER: wide vs narrow by realized committed ids per ms (rf_refaudit item 1).
    using strix::serve::WideRouteArbiter;
    constexpr unsigned period = 8U;
    // Serve one key: wide yields `wide_y`, narrow `narrow_y` ids/ms; returns the routes taken.
    const auto serve = [&](WideRouteArbiter& a, double wide_y, double narrow_y, unsigned rounds) {
        std::string routes;
        for (unsigned r = 0; r < rounds; ++r) {
            const bool wide = a.take_wide(period);
            routes += wide ? 'W' : 'N';
            a.observe(wide, wide ? wide_y * 100.0 : narrow_y * 100.0, 100.0, true);
        }
        return routes;
    };
    // Exploration: wide until 2 samples, narrow until 2 samples (its first round is the switch tail, not a sample).
    WideRouteArbiter loses;
    const auto first = serve(loses, 1.0, 1.1, 5U);
    expect(first == "WWNNN", "explore wide twice, then narrow past its switch round");
    expect(loses.settled() && loses.samples[0] == 2U && loses.samples[1] == 2U, "switch round is not a sample");
    // Narrow wins (C8 -4.2 %, C64 -12.1 % cells): the wide route only runs as a probe_rounds probe per period.
    // One cycle = period - 1 served rounds + probe_rounds probe rounds.
    constexpr unsigned probe = WideRouteArbiter::probe_rounds;
    constexpr unsigned cycle = period - 1U + probe;
    const auto steady = serve(loses, 1.0, 1.1, 4U * cycle);
    expect(static_cast<std::size_t>(std::count(steady.begin(), steady.end(), 'W')) == 4U * probe,
           "losing wide route runs probe_rounds per cycle only");
    expect(steady.find(std::string(probe, 'W')) != std::string::npos &&
           steady.find(std::string(probe + 1U, 'W')) == std::string::npos, "probes are probe_rounds rounds");
    // Every probe re-measures the losing route by probe_rounds - 1 samples (the switch round is dropped), and the
    // return round to the served route is dropped too.
    expect(probe >= 3U && loses.samples[1] == 2U + 4U * (probe - 1U), "a probe yields probe_rounds - 1 samples");
    // Narrow: 4 cycles of period - 1 served rounds, the first round of cycles 2..4 returns from a probe.
    expect(loses.samples[0] == 2U + 4U * (period - 1U) - 3U, "the round back from a probe is not a sample");
    // Wide wins: it serves, narrow is the probe.
    WideRouteArbiter wins;
    const auto won = serve(wins, 1.2, 1.0, 5U + cycle);
    expect(won.substr(0, 5U) == "WWNNN", "same exploration order");
    expect(static_cast<std::size_t>(std::count(won.begin() + 5, won.end(), 'N')) == WideRouteArbiter::probe_rounds,
           "winning wide route keeps serving, narrow probed");
    // A change of yield flips the route within the EWMA horizon.
    const auto flipped = serve(wins, 0.5, 1.0, 3U * period);
    // Three wide rounds (one switch round, two EWMA samples) flip it; then two probes of probe_rounds in 3 periods.
    expect(static_cast<std::size_t>(std::count(flipped.begin(), flipped.end(), 'N')) >= 3U * period - 3U - 2U * probe &&
           flipped.back() == 'N',
           "yield drop moves the key to narrow");
    // Unclean rounds (captures, prompt rows, riders) never price a route.
    WideRouteArbiter unclean;
    for (unsigned r = 0; r < 6U; ++r) unclean.observe(unclean.take_wide(period), 50.0, 10.0, false);
    expect(unclean.samples[0] == 0U && unclean.samples[1] == 0U, "unclean rounds are not samples");
    // Zero committed ids / zero ms are ignored.
    WideRouteArbiter zero;
    zero.observe(true, 0.0, 10.0, true);
    zero.observe(true, 10.0, 0.0, true);
    expect(zero.samples[1] == 0U, "degenerate rounds are not samples");
    // Equal yields keep the wide (incumbent wide behaviour on ties).
    WideRouteArbiter tie;
    const auto tied = serve(tie, 1.0, 1.0, 5U + period - 1U);
    expect(tied.substr(5U) == std::string(period - 1U, 'W'), "tie keeps wide");
}

void test_planner_fixed() {
    const strix::serve::CycleCost prior;
    strix::serve::ProposalDepthPlanner planner;
    const std::vector<strix::serve::ProposalDepthLane> lanes(3U);
    std::array<std::uint32_t, 3> rooms{7U, 7U, 3U};
    planner.plan(rooms, lanes, 12U, 0U, prior, 0.5, 1.0, 7U);
    expect(rooms == std::array<std::uint32_t, 3>{7U, 5U, 0U}, "spare rows bound fixed rooms in rotation order");
    rooms = {7U, 7U, 3U};
    planner.plan(rooms, lanes, 20U, 1U, prior, 0.5, 1.0, 4U);
    expect(rooms == std::array<std::uint32_t, 3>{4U, 4U, 3U}, "K caps every lane, room caps a short lane");
    // Per-lane admission: a lane that keeps most drafts runs K, a lane that rejects keeps its measured prefix.
    const std::array<double, 7> tried{8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0};
    const std::array<double, 7> high{8.0, 7.0, 7.0, 6.0, 6.0, 5.0, 5.0};
    const std::array<double, 7> low{1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<strix::serve::ProposalDepthLane> mixed{{tried, high}, {tried, low}};
    std::array<std::uint32_t, 2> two{7U, 7U};
    planner.plan(two, mixed, 20U, 0U, prior, 0.5, 1.0, 7U, 2.0);
    expect(two[0] == 7U, "admitted lane runs K");
    expect(two[1] == strix::serve::measured_proposal_prefix(mixed[1], 7U, 0.5, 1.0).depth && two[1] < 7U,
           "lane below the admission keeps its trimmed measured prefix");
}

void test_lane_admission() {
    using strix::serve::fixed_lane_prefix;
    using strix::serve::served_proposal_prefix;
    const std::array<double, 7> tried{8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0};
    const std::array<double, 7> high{8.0, 7.0, 7.0, 6.0, 6.0, 5.0, 5.0};
    const std::array<double, 7> low{2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const strix::serve::ProposalDepthLane h{tried, high}, l{tried, low};
    expect(fixed_lane_prefix(h, 7U, 0U, 0.0, 0.5, 1.0).depth == 0U, "switch off admits nothing");
    expect(fixed_lane_prefix(l, 7U, 7U, 0.0, 0.5, 1.0).depth == 7U, "min_accept 0 admits every lane");
    expect(fixed_lane_prefix(h, 5U, 7U, 0.0, 0.5, 1.0).depth == 5U, "room caps K");
    expect(fixed_lane_prefix(h, 0U, 7U, 0.0, 0.5, 1.0).depth == 0U, "no room, no draft");
    const auto hk = fixed_lane_prefix(h, 7U, 7U, 2.0, 0.5, 1.0);
    expect(hk.depth == 7U && hk.accepted > 2.0, "high-acceptance lane admitted at 2 kept tokens");
    expect(fixed_lane_prefix(l, 7U, 7U, 2.0, 0.5, 1.0).depth == 0U, "low-acceptance lane not admitted");
    const auto trimmed = strix::serve::measured_proposal_prefix(l, 7U, 0.5, 1.0);
    const auto served = served_proposal_prefix(l, 7U, 0.5, 1.0, 7U, 2.0);
    expect(served.depth == trimmed.depth && served.accepted == trimmed.accepted, "not admitted = incumbent prefix");
    expect(served_proposal_prefix(h, 7U, 0.5, 1.0, 0U, 0.0).depth ==
           strix::serve::measured_proposal_prefix(h, 7U, 0.5, 1.0).depth, "off = incumbent prefix");
}

void test_candidate_ladder() {
    using strix::serve::next_candidate_depth;
    auto ladder = [](std::uint32_t max_room, bool every, std::uint32_t fixed) {
        std::vector<std::uint32_t> out;
        for (std::uint32_t d = 1U; d <= max_room; d = next_candidate_depth(d, max_room, every, fixed)) {
            out.push_back(d);
            if (d == max_room) break;
        }
        return out;
    };
    expect(ladder(15U, false, 0U) == std::vector<std::uint32_t>{1U, 2U, 4U, 8U, 15U}, "incumbent ladder unchanged");
    expect(ladder(15U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 7U, 14U, 15U}, "ladder offers K=7");
    expect(ladder(7U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 7U}, "K at the room edge");
    expect(ladder(5U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 5U}, "K beyond the room is not offered");
    expect(ladder(4U, true, 3U) == std::vector<std::uint32_t>{1U, 2U, 3U, 4U}, "calibrated ladder offers every depth");
}

}  // namespace

// Every chooser that forces K reads forced_fixed_depth(): K when forced, 0 when priced (rf_refaudit review P2).
// The process switches are read once, so the site checks run in the ctest entries that set
// STRIX_SPEC_FIXED_DEPTH=7 with and without STRIX_SPEC_FIXED_DEPTH_PRICED=1.
void test_forced_sites() {
    using strix::spec::draft::forced_fixed_depth;
    static_assert(forced_fixed_depth(7U, false) == 7U && forced_fixed_depth(7U, true) == 0U &&
                  forced_fixed_depth(0U, false) == 0U && forced_fixed_depth(0U, true) == 0U);
    const auto fixed = strix::spec::draft::fixed_depth();
    const bool priced = strix::spec::draft::fixed_depth_priced();
    expect(forced_fixed_depth() == (priced ? 0U : fixed), "one forced value for every site");
    if (fixed != 7U) return;
    // Lane round depth: arms 0, 1, 2, 4, 8 and the offered K = 7; K is priced far below depth 2.
    strix::spec::RoundDepth lane(8U, 4U);
    lane.observe(0U, 0.0, 8.0);
    lane.observe(1U, 0.8, 9.0);
    lane.observe(2U, 1.9, 10.0);
    lane.observe(4U, 2.0, 30.0);
    lane.observe(7U, 1.0, 60.0);
    lane.observe(8U, 1.0, 70.0);
    const auto lane_pick = lane.choose(false).depth;
    expect(priced ? lane_pick == 2U : lane_pick == 7U, "lane depth: forced takes K, priced takes the best arm");
    // Cohort measured depth (cohort_decode measured_depth path): K's shape costs far above plain.
    strix::spec::MeasuredRoundDepth cohort;
    using Shape = strix::spec::MeasuredRoundDepth::Shape;
    cohort.observe(Shape{}, 10.0, 1.0);
    cohort.observe(Shape{7U, 1U, 7U}, 1000.0, 2.0);
    const std::array candidates{strix::spec::MeasuredRoundDepth::Candidate{Shape{7U, 1U, 7U}, 2.0}};
    const auto cohort_pick = cohort.choose(1U, candidates, false).shape.depth;
    expect(priced ? cohort_pick == 0U : cohort_pick == 7U, "measured depth: forced takes K, priced keeps plain");
    // Proposal planner (cohort_decode dynamic depth): priced passes 0, so no lane is forced to K.
    const strix::serve::CycleCost prior;
    strix::serve::ProposalDepthPlanner planner;
    const std::vector<strix::serve::ProposalDepthLane> lanes(2U);
    std::array<std::uint32_t, 2> rooms{7U, 7U};
    planner.plan(rooms, lanes, 20U, 0U, prior, 0.05, 1.0, forced_fixed_depth());
    expect(priced ? rooms[0] < 7U : rooms[0] == 7U, "planner: forced K untrimmed, priced trims a low-acceptance lane");
}

int main() {
    test_forced_sites();
    if (strix::spec::draft::fixed_depth() != 0U) {  // the forced / priced site entries run the site checks only
        if (failures != 0) return 1;
        std::puts("spec fixed depth site tests PASS");
        return 0;
    }
    test_fixed_depth_k();
    test_round_work_fixed();
    test_round_work_fixed_priced();
    test_wide_route_arbiter();
    test_planner_fixed();
    test_lane_admission();
    test_candidate_ladder();
    if (failures != 0) return 1;
    std::puts("spec fixed depth tests PASS");
    return 0;
}
