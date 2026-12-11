// Host-only tests for the shared row budget planner.
#include "strix/attn/hip_decode_wmma.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cohort_window_plan.hpp"
#include "strix/serve/resident_window_policy.hpp"
#include "strix/serve/row_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>
#include <iostream>
#include <numeric>
#include <vector>

using namespace strix::serve;

namespace {
int failures = 0;
void check(bool value, const char* label) {
    if (!value) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}
bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

std::uint32_t total(const RowPlan& plan) { return std::accumulate(plan.rows.begin(), plan.rows.end(), 0u); }

std::vector<LaneDemand> lanes(std::uint32_t count, std::uint32_t min_rows, std::uint32_t max_rows,
                              std::uint32_t remaining = 1000) {
    std::vector<LaneDemand> out(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        out[i].lane = i; out[i].remaining_tokens = remaining; out[i].min_rows = min_rows; out[i].max_rows = max_rows;
    }
    return out;
}

// Expected tokens of a lane with r rows at a flat acceptance a: 1 + a + ... + a^(r-1).
double useful(std::uint32_t rows, double a) {
    double sum = 0, value = 1;
    for (std::uint32_t i = 0; i < rows; ++i) { sum += value; value *= a; }
    return sum;
}

void cohort_window_pricing_test() {
    auto demands = lanes(8U, 1U, 2U);
    constexpr std::array<CohortWindowBudget, 3> offers{{{8U, 8U}, {16U, 8U}, {8U, 4U}}};
    std::array<double, 16> verify;
    verify.fill(19.9);
    std::fill_n(verify.begin(), 8, 10.0);
    const CycleCost cheap_draft{10.0, 0.0, 0.0, 0.0, 0.0, verify};
    const auto wide = price_cohort_windows(demands, offers, cheap_draft, 1.0);
    check(wide.budget == 16U && wide.session_limit == 8U &&
              wide.rows == std::vector<std::uint32_t>(8U, 2U),
          "a small positive cost improvement elects the wider pass");

    demands.front().remaining_tokens = 1U;
    verify.fill(15.0);
    std::fill_n(verify.begin(), 8, 10.0);
    const auto mixed = price_cohort_windows(demands, offers, cheap_draft, 1.0);
    check(mixed.budget == 16U && mixed.session_limit == 8U &&
              mixed.rows == std::vector<std::uint32_t>{1U, 2U, 2U, 2U, 2U, 2U, 2U, 2U},
          "a budget tail keeps its anchor alongside the other lanes' drafts");
    const auto packed = pack_cohort_windows(mixed.rows, {mixed.budget, mixed.session_limit});
    check(packed.size() == 1U && packed.front().rows == 15U &&
              packed.front().entries.front().rows == 1U,
          "the mixed pass keeps the priced physical shape");

    auto expensive_draft = cheap_draft;
    expensive_draft.draft_row_ms = 100.0;
    const auto plain = price_cohort_windows(demands, offers, expensive_draft, 1.0);
    check(plain.budget == 8U && plain.session_limit == 8U &&
              plain.rows == std::vector<std::uint32_t>(8U, 1U),
          "an exact tie keeps the first geometry when drafts cost too much");
}

void certain_cohort_test() {
    auto demand = lanes(64U, 1U, 1U);
    const std::array<float, 1> certain{1.0F};
    for (auto& lane : demand) {
        lane.waited_ms = static_cast<double>(lane.lane);
        lane.accept = certain;
    }
    const CycleCost price{1.0, 0.125, 0.125, 0.0};
    RowLimits limits;
    limits.rows_per_forward = 64U;
    limits.drain = true;
    limits.uniform_windows = true;
    RowPlanner planner;
    const auto& full = planner.plan(demand, price, limits);
    check(full.rows == std::vector<std::uint32_t>(64, 1U) && near(full.expected_tokens, 64.0) &&
          near(full.expected_ms, 17.0), "certain cohort admits every lane at capacity");
    limits.max_cycle_ms = 9.0;
    const auto& bounded = planner.plan(demand, price, limits);
    check(total(bounded) == 32U && bounded.rows.front() == 0U && bounded.rows.back() == 1U,
          "certain cohort still parks by priority under a wall limit");
    limits.max_cycle_ms = 0.0;
    const std::array<float, 1> uncertain{0.5F};
    demand[0].accept = uncertain;
    check(near(planner.plan(demand, price, limits).expected_tokens, 63.5),
          "non-certain anchor retains its acceptance price");
}

void large_cohort_confidence_test() {
    auto demand = lanes(64, 1, 8);
    const std::array<float, 8> high{1, 1, 1, 1, 1, 1, 1, 1};
    const std::array<float, 8> low{1, 0.5f, 0, 0, 0, 0, 0, 0};
    for (auto& lane : demand) lane.accept = lane.lane % 2U == 0U ? high : low;
    const CycleCost cost{1000.0, 1.0, 0.0, 0.0};
    RowLimits limits;
    limits.rows_per_forward = 320;
    RowPlanner planner;
    const auto first = planner.plan(demand, cost, limits).rows;
    check(first.size() == 64 && std::accumulate(first.begin(), first.end(), 0U) == 320,
          "C64 allocates 320 offered rows");
    for (std::size_t i = 0; i < first.size(); ++i)
        check(first[i] == (i % 2U == 0U ? 8U : 2U), "C64 grows the higher-confidence prefixes first");

    std::reverse(demand.begin(), demand.end());
    const auto& reversed = planner.plan(demand, cost, limits).rows;
    check(std::equal(first.rbegin(), first.rend(), reversed.begin(), reversed.end()),
          "C64 plan follows lane IDs across input permutations");

    limits.max_cycle_ms = 1064.0;
    const auto& limited = planner.plan(demand, cost, limits);
    check(total(limited) == 64 && near(limited.expected_tokens, 64),
          "C64 latency bound keeps all anchors before drafts");
}

void measured_depth_test() {
    auto demand = lanes(2U, 1U, 4U);
    const std::array strong{1.0F, 0.9F, 0.9F, 0.9F};
    const std::array weak{1.0F, 0.4F, 0.4F, 0.4F};
    demand[0].accept = strong;
    demand[1].accept = weak;
    const std::array walls{0.0, 10.0, 11.0, 12.0, 30.0, 31.0, 32.0, 33.0};
    CycleCost cost{10.0, 0.0, 0.0, 0.5, 1.0, walls};
    RowPlanner planner;
    const auto first = planner.plan(demand, cost, RowLimits{});
    check(first.rows == std::vector<std::uint32_t>{3U, 1U} && near(first.expected_ms, 13.0),
          "measured width and confidence buy only two rows from the strong lane");
    check(planner.plan(demand, cost, RowLimits{}).rows == first.rows, "priced depths repeat deterministically");
    std::reverse(demand.begin(), demand.end());
    check(planner.plan(demand, cost, RowLimits{}).rows == std::vector<std::uint32_t>{1U, 3U},
          "priced depths follow lane confidence and retain lane identity");
    cost.measured_verify_ms = {};
    check(total(planner.plan(demand, cost, RowLimits{})) > total(first), "cold linear price chooses a wider total");
}

void cost_model_tests() {
    // The priors with a = 0.9: four lanes hold four rows each and eight lanes fill 32 rows.
    const std::array<std::uint32_t, 4> totals{4, 8, 16, 32};
    RowLimits limits; limits.rows_per_forward = 32; limits.totals = totals;
    auto four = lanes(4, 2, 8);
    RowPlan plan = plan_rows(four, CycleCost{}, limits, 0.9);
    check(plan.rows == std::vector<std::uint32_t>{4, 4, 4, 4}, "C=4 priors give four rows per lane");
    check(near(plan.expected_ms, 48 + 7.5 * 16), "C=4 cycle time");
    check(near(plan.expected_tokens, 4 * useful(4, 0.9)), "C=4 expected tokens");
    auto eight = lanes(8, 2, 8);
    plan = plan_rows(eight, CycleCost{}, limits, 0.9);
    check(plan.rows == std::vector<std::uint32_t>(8, 4u), "C=8 priors give four rows per lane");

    // Lane and draft terms: a lane with r rows drafts r - 1 of them.
    CycleCost cost; cost.fixed_ms = 10; cost.row_ms = 2; cost.lane_ms = 3; cost.draft_row_ms = 1;
    RowLimits fixed; fixed.rows_per_forward = 6; const std::array<std::uint32_t, 1> six{6}; fixed.totals = six;
    auto two = lanes(2, 1, 3);
    plan = plan_rows(two, cost, fixed);
    check(plan.rows == std::vector<std::uint32_t>{3, 3}, "single qualified total is used");
    check(near(plan.expected_ms, 10 + 2 * 6 + 3 * 2 + 1 * 4), "lane and draft cost terms");

    // A fixed draft charge is paid once. The solver can take two profitable rows even when one would lose.
    const auto offers = lanes(2, 1, 2);
    CycleCost mixed{10.0, 0.0, 0.0, 1.0, 3.0};
    plan = plan_rows(offers, mixed, RowLimits{}, 0.75);
    check(total(plan) == 4U && near(plan.expected_ms, 15.0), "two rows can amortize the proposal charge");
    mixed.draft_fixed_ms = 6.0;
    plan = plan_rows(offers, mixed, RowLimits{}, 0.75);
    check(total(plan) == 2U && near(plan.expected_ms, 10.0), "unprofitable proposals keep the plain round");

    // Nothing to run.
    plan = plan_rows({}, CycleCost{}, RowLimits{});
    check(plan.rows.empty() && plan.expected_ms == 0 && plan.expected_tokens == 0, "empty demand");
    auto done = lanes(2, 2, 8, 0);
    plan = plan_rows(done, CycleCost{}, RowLimits{});
    check(total(plan) == 0 && plan.expected_ms == 0, "finished lanes get no rows");
}

void monotone_tests() {
    // A higher flat acceptance never buys fewer rows.
    RowLimits limits; limits.rows_per_forward = 32;
    for (std::uint32_t count : {1u, 2u, 4u, 8u}) {
        auto demand = lanes(count, 1, 8);
        std::uint32_t previous = 0;
        double previous_tokens = 0;
        for (int step = 0; step <= 100; ++step) {
            const RowPlan plan = plan_rows(demand, CycleCost{}, limits, step / 100.0);
            check(total(plan) >= previous, "total rows monotone in the prior");
            check(plan.expected_tokens + 1e-12 >= previous_tokens, "expected tokens monotone in the prior");
            previous = total(plan); previous_tokens = plan.expected_tokens;
        }
        check(previous == std::min(32u, count * 8), "certain rows fill the limit");
    }
    // Raising one lane's history never lowers that lane's rows, at any level of the others.
    for (int others = 1; others <= 9; ++others) {
        std::uint32_t previous = 0;
        for (int step = 0; step <= 50; ++step) {
            auto demand = lanes(4, 1, 8);
            const std::vector<float> mine(8, static_cast<float>(step) / 50.0f);
            std::vector<float> first = mine; first[0] = 1.0f;
            demand[2].accept = first;
            const RowPlan plan = plan_rows(demand, CycleCost{}, limits, others / 10.0);
            check(plan.rows[2] >= previous, "lane rows monotone in its own acceptance");
            previous = plan.rows[2];
        }
    }
    // A lane with a better history gets at least the rows of a worse one.
    auto demand = lanes(3, 2, 8);
    const std::array<float, 8> good{1.0f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const std::array<float, 8> bad{1.0f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};
    demand[0].accept = bad; demand[2].accept = good;
    const RowPlan plan = plan_rows(demand, CycleCost{}, limits);
    check(plan.rows[2] >= plan.rows[1] && plan.rows[1] >= plan.rows[0], "rows follow acceptance");
    check(plan.rows[0] == 2, "poor lane keeps its minimum");
    // Short histories fall back to the prior; out-of-range values are clamped.
    auto pair = lanes(2, 1, 8);
    const std::array<float, 1> only_first{1.0f};
    pair[0].accept = only_first;
    RowPlan same = plan_rows(pair, CycleCost{}, limits, 0.8);
    check(same.rows[0] == same.rows[1], "missing history equals the prior");
    const std::array<float, 3> wild{7.0f, -1.0f, 0.9f};
    pair[0].accept = wild;
    same = plan_rows(pair, CycleCost{}, limits, 0.8);
    check(same.rows[0] == 1, "clamped zero acceptance stops the lane");
}

void limit_tests() {
    // Sweep: the plan never exceeds a limit, a lane's bounds or its remaining tokens.
    const std::array<std::uint32_t, 4> totals{4, 8, 16, 32};
    std::uint32_t seed = 12345;
    auto next = [&seed](std::uint32_t mod) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % mod; };
    for (int trial = 0; trial < 4000; ++trial) {
        const std::uint32_t count = 1 + next(12);
        std::vector<LaneDemand> demand(count);
        std::vector<std::vector<float>> history(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            demand[i].lane = i;
            demand[i].remaining_tokens = next(12);
            demand[i].min_rows = 1 + next(2);
            demand[i].max_rows = 1 + next(8);
            demand[i].waited_ms = next(5) * 50.0;
            history[i].resize(next(9));
            for (float& value : history[i]) value = static_cast<float>(next(101)) / 100.0f;
            demand[i].accept = history[i];
        }
        RowLimits limits;
        limits.rows_per_forward = (trial % 3 == 0) ? 8u : 32u;
        if (trial % 2 == 0) limits.totals = totals;
        limits.max_lanes = (trial % 5 == 0) ? 0u : 8u;
        limits.max_cycle_ms = (trial % 4 == 0) ? 150.0 : 0.0;
        const RowPlan plan = plan_rows(demand, CycleCost{}, limits);
        check(plan.rows.size() == count, "one entry per demand");
        std::uint32_t running = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint32_t rows = plan.rows[i];
            if (rows == 0) continue;
            ++running;
            const std::uint32_t floor = demand[i].min_rows;
            check(demand[i].remaining_tokens != 0, "finished lane not planned");
            check(rows >= floor, "running lane holds its minimum");
            check(rows <= std::max(floor, demand[i].max_rows), "lane max respected");
            check(rows <= std::max(floor, demand[i].remaining_tokens), "remaining tokens respected");
        }
        const std::uint32_t sum = total(plan);
        check(sum <= limits.rows_per_forward, "rows per forward respected");
        check(limits.max_lanes == 0 || running <= limits.max_lanes, "lane limit respected");
        check(plan.expected_tokens <= sum + 1e-9, "at most one token per row");
        const bool any = std::any_of(demand.begin(), demand.end(), [](const LaneDemand& d) { return d.remaining_tokens != 0; });
        check(any == (running != 0), "work is never left idle");
        if (running > 1) {
            check(limits.totals.empty() || std::find(totals.begin(), totals.end(), sum) != totals.end(), "total is qualified");
            check(limits.max_cycle_ms <= 0 || plan.expected_ms <= limits.max_cycle_ms, "latency guard respected");
        }
        const RowPlan again = plan_rows(demand, CycleCost{}, limits);
        check(again.rows == plan.rows && again.expected_tokens == plan.expected_tokens, "deterministic");
    }
    // Latency guard trims rows first, then lanes.
    RowLimits guard; guard.rows_per_forward = 32; guard.max_cycle_ms = 48 + 7.5 * 10;
    auto demand = lanes(4, 2, 8);
    RowPlan plan = plan_rows(demand, CycleCost{}, guard, 0.95);
    check(total(plan) == 10 && std::count(plan.rows.begin(), plan.rows.end(), 0u) == 0, "guard trims rows before lanes");
    guard.max_cycle_ms = 48 + 7.5 * 5;
    plan = plan_rows(demand, CycleCost{}, guard, 0.95);
    check(std::count(plan.rows.begin(), plan.rows.end(), 0u) == 2 && total(plan) == 5, "guard parks lanes when rows are not enough");
    // A one-row tail still holds the engine's physical minimum and counts one token.
    auto tail = lanes(1, 2, 8, 1);
    plan = plan_rows(tail, CycleCost{}, RowLimits{});
    check(plan.rows[0] == 2 && near(plan.expected_tokens, 1.0), "physical minimum on the last token");
}

void table_tests() {
    // The fixed table (8 rows for one lane, 4 for two, 2 for three or more) is what the planner
    // returns for a per-row cost that grows with the number of lanes, at the prior 0.8.
    RowLimits limits; limits.rows_per_forward = 16;
    CycleCost one; one.row_ms = 2.69;
    auto demand = lanes(1, 2, 8);
    check(plan_rows(demand, one, limits).rows == std::vector<std::uint32_t>{8}, "one lane: 8 rows");
    CycleCost two; two.row_ms = 10;
    demand = lanes(2, 2, 8);
    check(plan_rows(demand, two, limits).rows == std::vector<std::uint32_t>{4, 4}, "two lanes: 4 rows");
    CycleCost many; many.row_ms = 24;
    for (std::uint32_t count = 3; count <= 8; ++count) {
        demand = lanes(count, 2, 8);
        check(plan_rows(demand, many, limits).rows == std::vector<std::uint32_t>(count, 2u), "three or more lanes: 2 rows");
    }
    // One-row engines with eight rows per forward: one row per lane up to eight lanes.
    RowLimits small; small.rows_per_forward = 8; small.max_lanes = 8;
    for (std::uint32_t count = 1; count <= 12; ++count) {
        demand = lanes(count, 1, 1);
        const RowPlan plan = plan_rows(demand, CycleCost{}, small);
        check(total(plan) == std::min(count, 8u), "one row per lane up to eight");
        check(*std::max_element(plan.rows.begin(), plan.rows.end()) == 1, "never more than one row");
    }
}

void starvation_tests() {
    // 12 lanes, 8 per cycle, 1,000 cycles: the caller ages parked lanes and resets served ones.
    const std::array<std::uint32_t, 4> totals{4, 8, 16, 32};
    RowLimits limits; limits.rows_per_forward = 32; limits.totals = totals; limits.max_lanes = 8;
    auto demand = lanes(12, 2, 8, 1u << 30);
    std::vector<int> served(12, 0), gap(12, 0), worst(12, 0);
    for (int cycle = 0; cycle < 1000; ++cycle) {
        const RowPlan plan = plan_rows(demand, CycleCost{}, limits);
        check(std::count_if(plan.rows.begin(), plan.rows.end(), [](std::uint32_t r) { return r != 0; }) == 8, "eight lanes run");
        for (std::size_t i = 0; i < demand.size(); ++i) {
            if (plan.rows[i] != 0) { ++served[i]; gap[i] = 0; demand[i].waited_ms = 0; }
            else { worst[i] = std::max(worst[i], ++gap[i]); demand[i].waited_ms += plan.expected_ms; }
        }
    }
    check(*std::max_element(worst.begin(), worst.end()) <= 1, "no lane waits more than one cycle");
    check(*std::min_element(served.begin(), served.end()) >= 500, "every lane runs at least every other cycle");
    // Rows too: with a row limit below the lanes' minimum sum, parked lanes rotate in.
    RowLimits tight; tight.rows_per_forward = 8;
    auto wide = lanes(12, 2, 8, 1u << 30);
    std::vector<int> runs(12, 0);
    for (int cycle = 0; cycle < 1000; ++cycle) {
        const RowPlan plan = plan_rows(wide, CycleCost{}, tight);
        for (std::size_t i = 0; i < wide.size(); ++i) {
            if (plan.rows[i] != 0) { ++runs[i]; wide[i].waited_ms = 0; }
            else wide[i].waited_ms += plan.expected_ms;
        }
    }
    check(*std::min_element(runs.begin(), runs.end()) >= 300, "row-limited lanes rotate");
    // Longest-waiting first, lane id on ties, whatever the input order.
    auto order = lanes(3, 1, 1);
    order[0].lane = 7; order[1].lane = 3; order[2].lane = 5; order[2].waited_ms = 10;
    RowLimits single; single.max_lanes = 1;
    check(plan_rows(order, CycleCost{}, single).rows == std::vector<std::uint32_t>{0, 0, 1}, "longest wait first");
    order[2].waited_ms = 0;
    check(plan_rows(order, CycleCost{}, single).rows == std::vector<std::uint32_t>{0, 1, 0}, "ties break by lane id");
}

void snap_tests() {
    // Three lanes, each with its own history, snapped to a total of 8: the two rows beyond the
    // minimum go to the highest-value candidates.
    const std::array<std::uint32_t, 1> eight{8};
    RowLimits limits; limits.rows_per_forward = 8; limits.totals = eight;
    auto demand = lanes(3, 2, 8);
    const std::array<float, 4> low{1.0f, 0.9f, 0.2f, 0.2f};
    const std::array<float, 4> mid{1.0f, 0.9f, 0.6f, 0.1f};
    const std::array<float, 4> high{1.0f, 0.9f, 0.9f, 0.8f};
    demand[0].accept = low; demand[1].accept = mid; demand[2].accept = high;
    RowPlan plan = plan_rows(demand, CycleCost{}, limits);
    // Candidates: high row 3 = 0.81, high row 4 = 0.648, mid row 3 = 0.54, low row 3 = 0.18.
    check(plan.rows == std::vector<std::uint32_t>{2, 2, 4}, "snap keeps the highest-value rows");
    check(std::fabs(plan.expected_tokens - (3 * 1.9 + 0.81 + 0.648)) < 1e-5, "snap expected tokens");
    // Unsnapped, the same lanes buy more; the snapped plan is a prefix of the same ranking.
    RowLimits open; open.rows_per_forward = 32;
    const RowPlan free_plan = plan_rows(demand, CycleCost{}, open);
    for (std::size_t i = 0; i < 3; ++i) check(free_plan.rows[i] >= plan.rows[i], "snap only drops rows");
    // Equal values: earlier rows first, then lane id.
    auto flat = lanes(3, 1, 4);
    const std::array<std::uint32_t, 1> five{5};
    RowLimits tie; tie.rows_per_forward = 8; tie.totals = five;
    check(plan_rows(flat, CycleCost{}, tie).rows == std::vector<std::uint32_t>{2, 2, 1}, "ties break by lane");
    // Minimum rows that miss every total: pad up when the lanes allow it, else park.
    const std::array<std::uint32_t, 2> four_eight{4, 8};
    RowLimits pad; pad.rows_per_forward = 8; pad.totals = four_eight;
    auto three = lanes(3, 2, 8);
    CycleCost steep; steep.row_ms = 100;
    plan = plan_rows(three, steep, pad);
    check(total(plan) == 8 && std::count(plan.rows.begin(), plan.rows.end(), 0u) == 0, "pads up to a qualified total");
    auto capped = lanes(3, 2, 2);
    plan = plan_rows(capped, steep, pad);
    check(plan.rows == std::vector<std::uint32_t>{2, 2, 0}, "parks a lane when no total is reachable");
    capped[2].waited_ms = 5;
    plan = plan_rows(capped, steep, pad);
    check(plan.rows == std::vector<std::uint32_t>{2, 0, 2}, "the parked lane is the shortest-waiting one");
    // A lone lane that cannot reach a total still runs with its minimum.
    auto lone = lanes(1, 2, 3);
    plan = plan_rows(lone, CycleCost{}, pad);
    check(plan.rows == std::vector<std::uint32_t>{2}, "lone lane runs with its minimum");
    lone = lanes(1, 2, 6);
    RowLimits slow = pad; slow.max_cycle_ms = 1;
    plan = plan_rows(lone, CycleCost{}, slow);
    check(plan.rows == std::vector<std::uint32_t>{4}, "lone lane pads to the smallest total past the guard");
}
// Drain pacing: with nothing waiting a lane that ends first at its minimum rows buys no extra rows; the slowest
// lane keeps the full economics, so lanes that are alike (and a single lane) plan as without drain.
void drain_tests() {
    const CycleCost c8{13.3, 0.113, 0.13, 0.0};
    const std::vector<float> good{1.0F, 0.9F, 0.9F, 0.9F}, dead{1.0F, 0.0F};
    std::vector<LaneDemand> d(2);
    d[0].lane = 0; d[0].remaining_tokens = 99; d[0].max_rows = 4; d[0].accept = good;
    d[1].lane = 1; d[1].remaining_tokens = 100; d[1].max_rows = 2; d[1].accept = dead;
    RowLimits open, drain;
    drain.drain = true;
    check(plan_rows(d, c8, open).rows == std::vector<std::uint32_t>{4, 1}, "no drain: the good lane buys its rows");
    check(plan_rows(d, c8, drain).rows == std::vector<std::uint32_t>{1, 1}, "drain: a lane ahead of the slowest is paced");
    d[0].remaining_tokens = 100;
    check(plan_rows(d, c8, drain).rows == std::vector<std::uint32_t>{4, 1}, "drain: a tie with the slowest is not paced");
    d[0].remaining_tokens = 200;
    check(plan_rows(d, c8, drain).rows == std::vector<std::uint32_t>{4, 1}, "drain: the slowest lane keeps its rows");
    d[0].remaining_tokens = 99;
    d[1].rate = 2.0;  // the caller's running rate replaces this cycle's offer: lane 1 ends in 50 cycles
    check(plan_rows(d, c8, drain).rows == std::vector<std::uint32_t>{4, 1}, "drain: the caller's rate sets the bound");
    std::vector<LaneDemand> alike = lanes(4, 1, 8, 100);
    const std::vector<float> copy(8, 0.96F);
    for (auto& a : alike) a.accept = copy;
    check(plan_rows(alike, c8, drain).rows == plan_rows(alike, c8, open).rows, "drain: alike lanes plan as open");
    auto one = lanes(1, 1, 6, 10);
    check(plan_rows(one, c8, drain).rows == plan_rows(one, c8, open).rows, "drain: a single lane plans as open");
}
// A resident plane that only speeds an exact path stays only when it costs no KV slot.
void drafting_lane_tests() {
    // An 8-row forward lets 4 lanes hold a 2-row window (the DeepSeek incumbent cap of 4 drafting requests); a 16-row
    // forward lets all 8 live lanes keep one.
    static_assert(drafting_lanes(8) == 4 && drafting_lanes(16) == 8 && drafting_lanes(16, 3) == 4);
    check(drafting_lanes(0) == 0 && drafting_lanes(1) == 0 && drafting_lanes(2) == 1, "drafting lanes: small forwards");
    check(drafting_lanes(12) == 6 && drafting_lanes(12, 5) == 2, "drafting lanes: 12 rows");
}

void plane_slot_tests() {
    // Without a plane: 300 free of 1000 -> 3 slots of 100 bytes.
    check(resident_kv_slots(300, 1000, 0, 0, 100, 5) == 3, "plane: incumbent budget");
    check(resident_kv_slots(300, 1000, 0, 0, 100, 5, false) == 2,
          "paged: slot zero still needs its maximum backing allocation");
    const auto lazy_plane = resident_kv_slots_with_plane(300, 1000, 0, 0, 100, 5, 50, false);
    check(lazy_plane.slots == 3 && !lazy_plane.keep_plane, "paged: removing a plane uses the same lazy budget");
    const auto none = resident_kv_slots_with_plane(300, 1000, 0, 0, 100, 5, 0);
    check(none.slots == 3 && !none.keep_plane, "plane: no plane is the incumbent budget");
    const auto cheap = resident_kv_slots_with_plane(300, 1000, 0, 0, 100, 5, 10);  // without it 310 free: 3 slots
    check(cheap.slots == 3 && cheap.keep_plane, "plane: a plane that costs no slot stays");
    const auto costly = resident_kv_slots_with_plane(300, 1000, 0, 0, 100, 5, 50);  // without it 350 free: 4 slots
    check(costly.slots == 4 && !costly.keep_plane, "plane: a plane that costs a slot is released");
    check(costly.slots == resident_kv_slots(350, 1000, 0, 0, 100, 5), "plane: released count is the full budget");
    const auto declared = resident_kv_slots_with_plane(300, 1000, 800, 0, 100, 5, 100);  // declared cap: 1 -> 2
    check(declared.slots == 2 && !declared.keep_plane, "plane: a declared device budget counts the plane too");
    const auto capped = resident_kv_slots_with_plane(300, 1000, 0, 200, 100, 5, 50);  // KV cap 2 slots either way
    check(capped.slots == 2 && capped.keep_plane, "plane: an explicit KV cap the plane does not lower keeps it");
    const auto rows = resident_kv_slots_with_plane(300, 1000, 0, 0, 100, 3, 50);  // 3 rows either way
    check(rows.slots == 3 && rows.keep_plane, "plane: a row cap the plane does not lower keeps it");
    // Returning a plane cannot return the separately resident slot.
    const auto oversized = resident_kv_slots_with_plane(900, 1000, 0, 0, 10, 1000, 5000);
    check(oversized.slots == resident_kv_slots(990, 1000, 0, 0, 10, 1000) && !oversized.keep_plane,
          "plane: retain the separately resident slot bytes");
}

void secondary_target_capacity_tests() {
    check(cohort_target_rows({}, 1024U, 32U, 64U, 8U) == 512U, "C64 reserves all verify rows");
    check(cohort_target_rows({128U, 64U}, 1024U, 32U, 64U, 8U) == 128U, "token cap bounds the workspace");
    check(cohort_target_rows({4U, 0U}, 1024U, 32U, 64U, 8U) == 32U, "short native allocation floor");
    check(cohort_target_rows({}, 8U, 32U, UINT32_MAX, UINT32_MAX) == 8U, "native capacity wins without overflow");
}

void wide_reservation_tests() {
    constexpr CohortStepLimits capped{192U, 256U};
    static_assert(capped.rows(1024U) == 192U && capped.slots(256U) == 192U);
    static_assert(CohortStepLimits{}.slots(256U) == 256U);
    static_assert(cohort_verify_rows(256U, 8U, 1024U) == 1024U);
    static_assert(cohort_verify_rows(128U, 8U, 1024U) == 1024U);
    static_assert(cohort_verify_rows(UINT32_MAX, UINT32_MAX, 1024U) == 1024U);
    static_assert(cohort_verify_rows(0U, 8U, 1024U) == 0U);
    static_assert(cohort_verify_rows(256U, 0U, 1024U) == 0U);

    constexpr std::uint64_t mib = 1U << 20;
    constexpr std::uint64_t total = 96U * 1024U * mib;
    constexpr ResidentSlotFootprint slot{240U * mib, 155U * mib};
    constexpr auto free = 72U * 1024U * mib;
    check(resident_kv_slots(free, total, 0U, 0U, slot, 256U) == 256U, "wide: full observed capacity");
    check(resident_kv_slots(free, total, 64U * 1024U * mib, 0U, slot, 256U) == 149U,
          "wide: declared budget includes the already-resident weights and workspace");
    check(resident_kv_slots(free, total, 0U, slot.bytes * 128U, slot, 256U) == 128U,
          "wide: KV commitment caps the promised contexts");
    check(resident_kv_slots(100U, 1000U, 0U, 0U, ResidentSlotFootprint{100U, 99U}, 4U) == 1U &&
              resident_kv_slots(100U, 1000U, 0U, 0U, ResidentSlotFootprint{100U, 100U}, 4U) == 1U,
          "wide: only the resident portion of the first slot earns credit");
    check(resident_kv_slots(0U, 1000U, 0U, 0U, ResidentSlotFootprint{100U, 99U}, 4U) == 0U &&
              resident_kv_slots(0U, 1000U, 0U, 0U, ResidentSlotFootprint{100U, 100U}, 4U) == 1U,
          "wide: a partially resident first slot still needs room to grow");
    check(resident_kv_slots(100U, 1000U, 0U, 0U, ResidentSlotFootprint{100U, 101U}, 4U) == 0U,
          "wide: invalid credit is rejected");
}

void resident_cohort_plan_tests() {
    CohortRowGeometry geometry{64U, 32U, 1024U, 0U, 64U, true, true, true};
    const bool c64_wide = strix::env_flag_default_on("STRIX_SERVE_C64_WIDE_ROWS");
    const auto cuda = plan_cohort_rows(geometry, {192U, 64U}, false);
    check(cuda.decode_pass == 64U && cuda.verify_pass == 32U && cuda.wide_cohort == c64_wide &&
              cuda.mixed_rows(128U, 64U, 8U) == 128U && cuda.round_rows(384U) == (c64_wide ? 192U : 384U),
          "resident CUDA C64 without a verify reservation can borrow chunk workspace");
    const auto c64 = plan_cohort_rows(geometry, {192U, 64U}, true);
    check(c64.decode_pass == 64U && c64.verify_pass == (c64_wide ? 192U : 32U) &&
              c64.mixed_rows(128U, 64U, 8U) == (c64_wide ? 192U : 128U),
          "resident CUDA C64 reserves wide verify within the configured token cap");
    geometry.split_decode_rows = 16U;
    const auto hip_c64 = plan_cohort_rows(geometry, {192U, 64U}, true);
    check(hip_c64.decode_pass == 64U && hip_c64.verify_pass == 64U &&
              hip_c64.mixed_rows(128U, 64U, 8U) == (c64_wide ? 192U : 128U),
          "resident HIP C64 reserves mixed rows without changing the backend verify pass");
    geometry.slots = 63U;
    check(!plan_cohort_rows(geometry, {}, true).wide_cohort, "C63 retains its narrow reservation");
    geometry.slots = 65U;
    check(plan_cohort_rows(geometry, {}, true).wide_cohort, "C65 retains its wide reservation");
    geometry.slots = 64U;
    geometry.wide_cohort_enabled = false;
    check(!plan_cohort_rows(geometry, {}, true).wide_cohort, "the wide cohort master still disables C64");

    geometry.decode_rows = 128U;
    geometry.slots = 128U;
    geometry.wide_cohort_enabled = true;
    const auto wide = plan_cohort_rows(geometry, {192U, 128U}, true);
    check(wide.wide_cohort && wide.decode_pass == 128U && wide.verify_pass == 128U &&
              wide.mixed_rows(384U, 128U, 8U) == 192U && wide.round_rows(384U) == 192U,
          "resident HIP wide mode reserves verify separately and caps the combined round");
    geometry.wide_rows = false;
    const auto split = plan_cohort_rows(geometry, {192U, 128U}, true);
    check(split.decode_pass == 16U && split.verify_pass == 128U &&
              split.mixed_rows(384U, 128U, 8U) == 32U,
          "resident HIP split decode and verify retain their independent pass widths");

    {
        constexpr auto key = "STRIX_SERVE_MIXED_VERIFY_ROWS";
        const char* old = strix::envcfg::lookup_unrecorded(key);
        const bool present = old != nullptr;
        const std::string saved = present ? old : "";
#ifdef _WIN32
        check(_putenv_s(key, "64") == 0, "set mixed verify override");
#else
        check(setenv(key, "64", 1) == 0, "set mixed verify override");
#endif
        const auto incumbent = plan_cohort_rows(geometry, {64U, 128U}, true);
        geometry.bind_split_verify_override = true;
        const auto verify = plan_cohort_rows(geometry, {64U, 128U}, true);
#ifdef _WIN32
        check(_putenv_s(key, saved.c_str()) == 0, "restore mixed verify override");
#else
        check((present ? setenv(key, saved.c_str(), 1) : unsetenv(key)) == 0, "restore mixed verify override");
#endif
        check(incumbent.mixed_capacity == 32U && verify.mixed_capacity == 64U &&
              verify.decode_pass == split.decode_pass && verify.verify_pass == split.verify_pass,
              "an explicit split verify budget respects its own limit and preserves the decode pass");
    }

    const ResidentKvBudget budget{0U, 0U, 5U};
    check(budget.replacement_slots(300U, 1000U, 100U, {150U, 150U}, 0U) ==
          budget.plan(250U, 1000U, {150U, 150U}, 0U).slots,
          "resident recount returns only the replaced slot's incumbent bytes");
    check(budget.replacement_slots(300U, 1000U, 0U, {150U, 0U}, 50U) ==
          budget.plan(300U, 1000U, {150U, 0U}, 50U).slots,
          "resident recount preserves the lazy first slot and screen-plane decision");
}

// STRIX_HIP_VERIFY_ONE_PASS: C8 at depth K=4 (5-row lane windows, 40 rows) with a 16-row chunk. OFF keeps the
// chunk-bound placement (16-row passes = 15+15+10); armed, the whole round is one 40-row pass.
void hip_verify_one_pass_plan() {
    CohortRowGeometry geometry{.decode_rows = 8U, .short_verify_rows = 16U, .native_verify_rows = 64U,
        .split_decode_rows = 16U, .slots = 8U, .packed = true, .wide_rows = true, .wide_cohort_enabled = true};
    const auto off = plan_cohort_rows(geometry, {}, false);
    check(off.one_pass_rows == 0U && off.mixed_rows(16U, 8U, 5U) == 16U && off.mixed_rows(16U, 8U, 8U) == 16U,
          "one-pass OFF keeps the chunk-bound mixed rows");
    const auto pass_rows = off.mixed_rows(16U, 8U, 5U);
    unsigned passes = 0U;
    for (unsigned lanes = 8U; lanes != 0U; ++passes) lanes -= std::min(lanes, pass_rows / 5U);
    check(passes == 3U, "one-pass OFF splits a 40-row round into 15+15+10");
    geometry.one_pass_verify = true;
    const auto on = plan_cohort_rows(geometry, {}, false);
    check(on.decode_pass == off.decode_pass && on.verify_pass == off.verify_pass &&
              on.mixed_capacity == off.mixed_capacity && on.round_limit == off.round_limit &&
              on.extend_mixed_to_chunk == off.extend_mixed_to_chunk && on.wide_cohort == off.wide_cohort,
          "one-pass ON leaves decode and verify placement unchanged");
    check(on.one_pass_rows == 64U && on.mixed_rows(16U, 8U, 5U) == 40U && on.mixed_rows(16U, 8U, 8U) == 64U &&
              on.mixed_rows(16U, 1U, 5U) == 0U && on.mixed_rows(512U, 8U, 8U) == 64U,
          "one-pass ON verifies a 40-row round in ONE pass, capped at 64 rows");
    check(plan_cohort_rows(geometry, {32U, 0U}, false).mixed_rows(16U, 8U, 5U) == 32U,
          "one-pass respects the shared token budget");
    geometry.wide_rows = false;
    check(plan_cohort_rows(geometry, {}, false).one_pass_rows == 0U, "one-pass needs packed wide rows");
    geometry.wide_rows = true;
    geometry.packed = false;
    check(plan_cohort_rows(geometry, {}, false).one_pass_rows == 0U, "one-pass needs packed decode");
    geometry.packed = true;
    geometry.split_decode_rows = 0U;
    check(plan_cohort_rows(geometry, {}, false).one_pass_rows == 0U, "one-pass binds split (HIP) backends only");
    check(!hip_verify_one_pass_requested(false), "EXACT never arms one-pass verify");
}

void hip_decode_pass_widths() {
    constexpr auto replay = strix::exec::CohortProgramPolicy{.widths = strix::exec::CohortWidthMode::exact};
    for (const bool wide : {false, true}) {
        for (const unsigned reserved : {1U, 64U}) {
            const auto plan = plan_cohort_rows({.decode_rows = reserved, .short_verify_rows = 16U,
                .native_verify_rows = 64U, .split_decode_rows = 16U, .slots = reserved,
                .packed = true, .wide_rows = wide, .wide_cohort_enabled = true}, {}, false);
            check(plan.decode_pass == (wide ? reserved : std::min(reserved, 16U)),
                  "HIP packed pass cap follows the reservation and split policy");
            for (const unsigned live : {1U, 2U, 8U, 32U, 64U}) {
                if (live > reserved) continue;
                const auto passes = plan_cohort_passes(live, plan.decode_pass);
                const unsigned expected_count = wide || live <= 16U ? 1U : live / 16U;
                check(passes.count == expected_count, "HIP packed decode splits only beyond the short pass cap");
                for (unsigned pass = 0U; pass < passes.count; ++pass) {
                    const unsigned rows = passes.rows(pass);
                    check(rows == live / expected_count, "HIP packed decode has no reservation padding");
                    // The resident singleton takes its own step path. Only cohorts offer a width to replay.
                    if (live > 1U)
                        check(replay.decode_width(rows, plan.decode_pass) == rows,
                              "HIP packed cohort replay takes the live pass width");
                }
            }
        }
    }
}

void hip_live_cohort_tiles() {
    using strix::profile::Name;
    constexpr auto tiles = LiveCohortTiles::resolve(Name::fast, true, true, 64U, true);
    static_assert(tiles.enabled && LiveCohortTiles::resolve(Name::turbo, true, true, 32U, true).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::standard, true, true, 64U, true).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::fast, false, true, 64U, true).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::fast, true, false, 64U, true).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::fast, true, true, 64U, false).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::fast, true, true, 65U, true).enabled);
    static_assert(!LiveCohortTiles::resolve(Name::fast, true, true, 1U, true).enabled);

    static_assert(tiles.program_rows(1U, 64U, 1U, true) == 1U);
    static_assert(tiles.program_rows(8U, 64U, 0U, true) == 0U);
    static_assert(tiles.program_rows(8U, 64U, 8U, false) == 8U);
    static_assert(tiles.program_rows(8U, 64U, 64U, false) == 16U);
    static_assert(tiles.program_rows(8U, 64U, 8U, true) == 16U);
    static_assert(tiles.program_rows(8U, 8U, 8U, true) == 8U);
    static_assert(tiles.program_rows(17U, 64U, 32U, true) == 32U);
    static_assert(tiles.program_rows(33U, 64U, 33U, true) == 64U);
    static_assert(tiles.program_rows(64U, 64U, 64U, true) == 64U);
    static_assert(tiles.verify_rows(1U, 64U) == 64U && tiles.verify_rows(8U, 64U) == 16U);
    static_assert(tiles.verify_rows(9U, 64U) == 32U && tiles.verify_rows(32U, 64U) == 64U);
    static_assert(tiles.verify_rows(8U, 12U) == 12U && tiles.verify_rows(64U, 512U) == 64U);
    constexpr auto chained = LiveCohortTiles::resolve(Name::fast, true, true, 64U, true, true);
    static_assert(chained.chained_spec_round && chained.verify_rows(8U, 64U, true) == 64U);
    static_assert(chained.verify_rows(8U, 40U, true) == 40U && chained.verify_rows(8U, 64U, false) == 16U);
    static_assert(chained.verify_rows(32U, 64U, true) == 64U && chained.verify_rows(64U, 64U, true) == 64U);
    static_assert(!LiveCohortTiles::resolve(Name::standard, true, true, 64U, true, true).chained_spec_round);
    static_assert(!LiveCohortTiles::resolve(Name::fast, true, false, 64U, true, true).chained_spec_round);
    static_assert(!LiveCohortTiles{}.eager_lane_rows(64U) && tiles.eager_lane_rows(64U));

    constexpr auto wmma = strix::attn::HipDecodeWmma::resolve(Name::fast, "gfx1151", true);
    static_assert(wmma.enabled && !wmma.for_decode(false, true).enabled);
    // The launcher packs by the window rows it is given. A
    // window of verified rows packs them together; independent queries each
    // pack as one row, which keeps the one-panel BQ16 tile.
    static_assert(wmma.for_window(5U, 64U).max_window_rows == 5U && wmma.for_window(8U, 64U).max_window_rows == 8U);
    static_assert(wmma.for_decode(true, true).for_window(64U, 64U).max_window_rows == 1U);
    // Single-row windows also need a long visible KV window (e6d6e76bc9);
    // packed verify windows do not.
    constexpr auto long_keys = strix::attn::HipDecodeWmma::min_decode_keys;
    static_assert(wmma.for_decode(true, true).for_window(64U, long_keys).enabled);
    static_assert(!wmma.for_decode(true, true).for_window(64U, long_keys - 1U).enabled);
    static_assert(wmma.for_window(8U, 64U).enabled);

    std::array<strix::exec::CohortLane, 64> lanes{};
    for (unsigned row = 0; row < lanes.size(); ++row) lanes[row] = {row, row + 1U, row + 2U};
    const auto block = strix::exec::make_cohort_step(lanes, 64U, 64U, 128U);
    const auto view = strix::exec::step_lane_view(&block, nullptr, 64U, 64U);
    check(strix::exec::step_active_rows(block) == 64U && strix::state::lane_writes(view, 63U) &&
          strix::state::lane_slot(view, 63U) == 63U && !strix::state::lane_continues_window(view, 63U),
          "the eager descriptor exposes independent rows beyond the 32-bit mask");
}

// The served CUDA chain verify (M3FD: 8 slots, cohort programs captured, linear BF16 KV, window programs
// requested) declined on the cohort-preference term. Switch OFF keeps the incumbent predicate term for term.
void resident_window_admission_tests() {
    using strix::serve::ResidentWindowAdmission;
    using strix::serve::ResidentWindowDecline;
    using strix::serve::resident_window_admission;
    static constexpr ResidentWindowAdmission served_cuda{.hip = false, .requested = true, .slot_windows = true,
        .chain_beside_cohort = false, .slots = 8U, .cohort_step_graphs = true, .cohort_enabled = true,
        .step_graphs = true, .stable = true, .kv_windows = true, .verify_rows = false, .paged = false,
        .integer_projection = false, .tape_rows = 4096U};
    static_assert(resident_window_admission(served_cuda) == ResidentWindowDecline::cohort_preferred);
    // CUDA ignores slot_windows (the incumbent term was `!kBackendHip || !slot_windows_`).
    constexpr auto on = [] {
        auto in = served_cuda;
        in.chain_beside_cohort = true;
        return in;
    }();
    static_assert(resident_window_admission(on) == ResidentWindowDecline::none);
    // The switch only lifts the cohort term: every incumbent CUDA term still declines in order.
    constexpr auto with = [](auto edit) {
        auto in = ResidentWindowAdmission{.hip = false, .requested = true, .slot_windows = true,
            .chain_beside_cohort = true, .slots = 8U, .cohort_step_graphs = true, .cohort_enabled = true,
            .step_graphs = true, .stable = true, .kv_windows = true, .verify_rows = false, .paged = false,
            .integer_projection = false, .tape_rows = 4096U};
        edit(in);
        return resident_window_admission(in);
    };
    static_assert(with([](auto& in) { in.requested = false; }) == ResidentWindowDecline::off);
    static_assert(with([](auto& in) { in.step_graphs = false; }) == ResidentWindowDecline::step_graphs);
    static_assert(with([](auto& in) { in.stable = false; }) == ResidentWindowDecline::unstable);
    static_assert(with([](auto& in) { in.kv_windows = false; }) == ResidentWindowDecline::kv_form);
    static_assert(with([](auto& in) { in.paged = true; }) == ResidentWindowDecline::paged);
    static_assert(with([](auto& in) { in.integer_projection = true; }) == ResidentWindowDecline::integer_projection);
    static_assert(with([](auto& in) { in.tape_rows = 1U; }) == ResidentWindowDecline::tape);
    // One slot or no cohort programs: the switch is irrelevant (incumbent single-slot CLI route).
    static_assert(with([](auto& in) { in.chain_beside_cohort = false; in.slots = 1U; }) == ResidentWindowDecline::none);
    static_assert(with([](auto& in) { in.chain_beside_cohort = false; in.cohort_enabled = false; }) ==
                  ResidentWindowDecline::none);
    // HIP keeps its incumbent rule: slot windows replay beside the cohort cache, the CUDA switch has no effect.
    static_assert(with([](auto& in) { in.hip = true; in.verify_rows = true; }) == ResidentWindowDecline::none);
    static_assert(with([](auto& in) { in.hip = true; in.slot_windows = false; in.verify_rows = true; }) ==
                  ResidentWindowDecline::cohort_preferred);
    static_assert(with([](auto& in) { in.hip = true; in.verify_rows = false; }) == ResidentWindowDecline::verify_rows);
    static_assert(with([](auto& in) { in.hip = true; in.verify_rows = true; in.paged = true; }) ==
                  ResidentWindowDecline::none);  // HIP admits paged KV through kv_windows_supported()
    // Exhaustive incumbent equivalence with the switch OFF (both backends).
    for (unsigned bits = 0U; bits < (1U << 12U); ++bits) {
        const auto bit = [&](unsigned i) { return ((bits >> i) & 1U) != 0U; };
        ResidentWindowAdmission in{.hip = bit(0), .requested = bit(1), .slot_windows = bit(2),
            .chain_beside_cohort = false, .slots = bit(3) ? 8U : 1U, .cohort_step_graphs = bit(4),
            .cohort_enabled = bit(5), .step_graphs = bit(6), .stable = bit(7), .kv_windows = bit(8),
            .verify_rows = bit(9), .paged = bit(10), .integer_projection = bit(11), .tape_rows = 4096U};
        for (const unsigned tape : {1U, 4096U}) {
            in.tape_rows = tape;
            const bool cohort_first = (!in.hip || !in.slot_windows) && in.slots > 1U && in.cohort_step_graphs &&
                                      in.cohort_enabled;
            const bool available = in.requested && in.step_graphs && in.stable && in.kv_windows;
            const bool incumbent = !cohort_first && (in.hip ? available && in.verify_rows && (in.slot_windows || tape > 1U)
                                                            : available && !in.paged && !in.integer_projection && tape > 1U);
            check((resident_window_admission(in) == ResidentWindowDecline::none) == incumbent,
                  "window admission: switch OFF equals the incumbent predicate");
        }
    }
    check(strix::serve::chain_windows_receipt(false, false, "cohort_preferred") ==
              "strix-chain-windows/v1 requested=0 effective=0 reason=cohort_preferred",
          "chain windows receipt: declined");
    check(strix::serve::chain_windows_receipt(true, true, nullptr) ==
              "strix-chain-windows/v1 requested=1 effective=1 reason=none",
          "chain windows receipt: effective");
    check(std::string(strix::serve::resident_window_decline_name(ResidentWindowDecline::cohort_preferred)) ==
              "cohort_preferred", "decline name");
}

void resident_window_program_budget_tests() {
    constexpr ResidentKvBudget budget{0U, 0U, 8U};
    constexpr ResidentSlotFootprint linear{100U, 100U};
    constexpr ResidentSlotFootprint lazy{100U, 0U};
    const auto baseline = budget.plan(690U, 2000U, linear, 0U);
    check(baseline.slots == 7U && !baseline.keep_window_programs, "window budget: no optional allocation");
    const auto fits = budget.plan(690U, 2000U, linear, 0U, 5U);
    check(fits.slots == 7U && fits.keep_window_programs, "window budget: retain graphs at the seven-slot boundary");
    const auto loses_lane = budget.plan(690U, 2000U, linear, 0U, 6U);
    check(loses_lane.slots == 7U && !loses_lane.keep_window_programs, "window budget: drop graphs before the seventh slot");
    const auto with_prefix = budget.plan(690U, 2000U, linear, 0U, 5U, 1U);
    check(with_prefix.slots == 7U && !with_prefix.keep_window_programs, "window budget: protect the reserved prefix");
    const auto lazy_loses_lane = budget.plan(803U, 2000U, lazy, 0U, 5U);
    check(lazy_loses_lane.slots == 7U && !lazy_loses_lane.keep_window_programs,
          "window budget: reserve the whole lazy first slot");
    const auto plane = budget.plan(684U, 2000U, linear, 6U, 5U);
    check(plane.slots == 7U && !plane.keep_plane && plane.keep_window_programs,
          "window budget: count bytes returned by the existing plane decision");
    const auto keep_plane = budget.plan(690U, 2000U, linear, 6U, 6U);
    check(keep_plane.slots == 7U && keep_plane.keep_plane && !keep_plane.keep_window_programs,
          "window budget: keep the elected screen plane");
    const auto capped = ResidentKvBudget{1690U, 0U, 8U}.plan(1000U, 2000U, linear, 0U, 6U);
    check(capped.slots == 7U && !capped.keep_window_programs, "window budget: honor the declared device limit");
    const auto kv_capped = ResidentKvBudget{0U, 600U, 8U}.plan(690U, 2000U, linear, 0U, 20U);
    check(kv_capped.slots == 6U && kv_capped.keep_window_programs, "window budget: graph bytes are outside the KV cap");
    check(!budget.plan(690U, 2000U, linear, 0U, UINT64_MAX, 1U).keep_window_programs,
          "window budget: reject oversize charges without wraparound");
}

namespace window_geometry {
    using strix::kv::Form;
    using strix::serve::ResidentWindowGeometry;
    using strix::serve::resident_taped_window_limit;
    constexpr ResidentWindowGeometry linear{Form::bf16, 0U, 0U, 24U, 0U};
    constexpr ResidentWindowGeometry paged{Form::bf16, 128U, 0U, 24U, 0U};
    static_assert(linear != paged);
    static_assert(paged != ResidentWindowGeometry{Form::int8_token, 128U, 0U, 24U, 0U});
    static_assert(paged != ResidentWindowGeometry{Form::bf16, 16U, 0U, 24U, 0U});
    static_assert(paged != ResidentWindowGeometry{Form::bf16, 128U, 1U, 24U, 0U});
    static_assert(paged != ResidentWindowGeometry{Form::bf16, 128U, 0U, 24U, 1U});
    static_assert(resident_taped_window_limit(8U, 0U, 4096U, 32U) == 0U);
    static_assert(resident_taped_window_limit(8U, 4U, 4096U, 32U) == 4U);
    static_assert(resident_taped_window_limit(8U, 8U, 2U, 32U) == 2U);
    static_assert(resident_taped_window_limit(16U, 16U, 4096U, 8U) == 8U);
    static_assert(resident_taped_window_limit(8U, 16U, 4096U, 32U) == 8U);
}  // namespace window_geometry

// The round reply storage follows the configuration, never the first round.
void round_reply_storage_tests() {
    using strix::serve::RoundReplyStorage;
    using strix::serve::WideRoundInputs;
    using strix::serve::WideVerifyPlan;
    using strix::serve::wide_round_missing;
    constexpr WideVerifyPlan off{}, wide{512U, 0U};
    // Switch off: the incumbent flags bit for bit (chained = tiles or chain candidate, native adds async).
    for (const bool tiles : {false, true})
        for (const bool candidate : {false, true})
            for (const bool async : {false, true}) {
                const auto storage = RoundReplyStorage::resolve(tiles, off, candidate, async);
                check(storage.chained == (tiles || candidate) && storage.native == (tiles || candidate || async),
                      "reply storage: off plan keeps the incumbent flags");
                const auto widened = RoundReplyStorage::resolve(tiles, wide, candidate, async);
                check(widened.chained && widened.native, "reply storage: a wide plan always sizes the chained reply");
            }
    // The rf_widespec3 receipt shape: CUDA, live row tiles off, plain first round, no async reply.
    static_assert(!RoundReplyStorage::resolve(false, off, false, false).native);
    static_assert(RoundReplyStorage::resolve(false, wide, false, false).chained);
    // Chained words for the largest padded round fit the chained capacity: 1 + 512 + 2 * 64 <= 1 + 3 * 512.
    static_assert(1U + WideVerifyPlan::max_rows + 2U * WideVerifyPlan::max_lanes <= 1U + 3U * WideVerifyPlan::max_rows);
    static_assert(1U + WideVerifyPlan::max_rows + 2U * WideVerifyPlan::max_lanes > 1U + WideVerifyPlan::max_rows);

    constexpr WideRoundInputs all{true, true, true, true, true, true, true, true, true, true};
    static_assert(wide_round_missing(all) == nullptr);
    const auto without = [&](bool WideRoundInputs::*field) {
        auto inputs = all;
        inputs.*field = false;
        return std::string(wide_round_missing(inputs));
    };
    check(without(&WideRoundInputs::drafter) == "eager:no-resident-drafter", "wide round: drafter");
    check(without(&WideRoundInputs::resident) == "eager:host-fed-inputs", "wide round: resident");
    check(without(&WideRoundInputs::greedy) == "eager:sampled-round", "wide round: sampled");
    check(without(&WideRoundInputs::chained_reply) == "eager:chained-reply-storage", "wide round: chained reply");
    check(without(&WideRoundInputs::tape_staging) == "eager:tape-staging", "wide round: tape staging");
    check(without(&WideRoundInputs::round_admitted) == "eager:round-graph-not-admitted", "wide round: admitted");
    check(without(&WideRoundInputs::launch_ok) == "eager:round-launch-failed", "wide round: launch");
    check(without(&WideRoundInputs::allocation_ok) == "eager:round-allocation-failed", "wide round: allocation");
    check(without(&WideRoundInputs::chain_plan) == "eager:no-chain-plan", "wide round: chain plan");
    check(without(&WideRoundInputs::next_lanes) == "eager:no-successor-lanes", "wide round: successor lanes");
    // No new stderr literal carries the lever's decline word.
    for (const auto field : {&WideRoundInputs::drafter, &WideRoundInputs::resident, &WideRoundInputs::greedy,
                             &WideRoundInputs::chained_reply, &WideRoundInputs::tape_staging,
                             &WideRoundInputs::round_admitted, &WideRoundInputs::launch_ok,
                             &WideRoundInputs::allocation_ok, &WideRoundInputs::chain_plan,
                             &WideRoundInputs::next_lanes})
        check(without(field).find("declin") == std::string::npos, "wide round: neutral sub-condition text");
}

// Served slot tapes: on CUDA served windows tape every slot with slot 0's rows; HIP keeps the incumbent rule.
void served_slot_tape_tests() {
    using strix::serve::ServedSlotTapes;
    using strix::serve::WideVerifyPlan;
    using strix::serve::served_slot_tapes;
    for (const bool windows : {false, true})
        for (const bool model : {false, true})
            for (const bool rows : {false, true})
                for (const bool limit : {false, true})
                    for (const unsigned slot0 : {0U, 8U, 16U}) {
                        const bool incumbent = windows && model && (rows || (limit && slot0 != 0U));
                        const bool cuda = incumbent || (windows && model && slot0 == 8U);
                        check(served_slot_tapes(ServedSlotTapes{windows, model, rows, limit, false, slot0, 8U, true}) ==
                                  cuda,
                              "slot tapes: CUDA served windows tape every slot with slot 0's rows");
                        if (incumbent)
                            check(served_slot_tapes(ServedSlotTapes{windows, model, rows, limit, true, slot0, 8U, true}),
                                  "slot tapes: a wide plan never removes a tape");
                        // HIP: the wide plan changes nothing (slot bytes, multi-slot window programs).
                        for (const bool wide : {false, true})
                            check(served_slot_tapes(ServedSlotTapes{windows, model, rows, limit, wide, slot0, 8U, false}) ==
                                      incumbent,
                                  "slot tapes: HIP keeps the incumbent rule with or without a wide plan");
                    }
    // The T1 / fixed-depth receipt shape: CUDA, verify rows declined, limit 8, slot 0 taped with 8 rows. Every slot
    // tapes with or without a wide plan (untaped slots replayed each partial lane serially on the host).
    static_assert(served_slot_tapes(ServedSlotTapes{true, true, false, false, false, 8U, 8U, true}));
    static_assert(served_slot_tapes(ServedSlotTapes{true, true, false, false, true, 8U, 8U, true}));
    static_assert(WideVerifyPlan::lane_rows == 8U);
    // The same T1 shape on HIP binds no slot tapes.
    static_assert(!served_slot_tapes(ServedSlotTapes{true, true, false, false, true, 8U, 8U, false}));
    // A wide plan alone needs served windows, the model's slot tapes, one wide lane and slot 0's rows.
    static_assert(!served_slot_tapes(ServedSlotTapes{false, true, false, false, true, 8U, 8U, true}));
    static_assert(!served_slot_tapes(ServedSlotTapes{true, false, false, false, true, 8U, 8U, true}));
    static_assert(!served_slot_tapes(ServedSlotTapes{true, true, false, false, true, 0U, 8U, true}));
    static_assert(served_slot_tapes(ServedSlotTapes{true, true, false, false, true, 4U, 4U, true}));
    static_assert(!served_slot_tapes(ServedSlotTapes{true, true, false, false, false, 1U, 1U, true}));
    static_assert(!served_slot_tapes(ServedSlotTapes{true, true, false, false, true, 16U, 8U, true}));
}
}  // namespace

int main() {
    cohort_window_pricing_test();
    certain_cohort_test();
    cost_model_tests();
    measured_depth_test();
    large_cohort_confidence_test();
    monotone_tests(); limit_tests(); table_tests(); starvation_tests(); snap_tests(); drain_tests();
    plane_slot_tests(); secondary_target_capacity_tests(); wide_reservation_tests(); resident_cohort_plan_tests(); drafting_lane_tests();
    hip_decode_pass_widths();
    hip_verify_one_pass_plan();
    hip_live_cohort_tiles();
    resident_window_program_budget_tests();
    resident_window_admission_tests();
    round_reply_storage_tests();
    served_slot_tape_tests();
    std::cout << "row budget failures: " << failures << '\n';
    return failures ? 1 : 0;
}
