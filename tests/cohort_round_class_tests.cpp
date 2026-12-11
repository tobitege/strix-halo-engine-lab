// Host tests for the round class price (strix/serve/round_class_price.hpp) and its binding in the shared cohort
// decoder (post-draft priced rounds): the depth class is chosen before the drafter runs from lane acceptance and
// measured round walls, every drafted row is verified, ids equal each request's solo greedy run.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/round_class_price.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace strix::serve;

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

void test_class_depths() {
    check(round_class_depths(0U).empty(), "cap 0: no class");
    check(round_class_depths(1U) == std::vector<std::uint32_t>{1U}, "cap 1: one class");
    check((round_class_depths(2U) == std::vector<std::uint32_t>{1U, 2U}), "cap 2: 1 and the cap");
    check((round_class_depths(3U) == std::vector<std::uint32_t>{1U, 3U}), "cap 3: power-of-two windows 2 and 4");
    check((round_class_depths(7U) == std::vector<std::uint32_t>{1U, 3U, 7U}), "cap 7: windows 2, 4, 8");
}

void test_lane_tokens() {
    const std::vector<double> none;
    const RoundClassLane cold{none, none, 3U};
    // unobserved: every depth at the prior
    check(std::abs(round_class_lane_tokens(cold, 3U, 0.8, 2.0) - (1.0 + 0.8 + 0.64 + 0.512)) < 1e-12, "cold lane at prior");
    check(round_class_lane_tokens(cold, 0U, 0.8, 2.0) == 1.0, "depth 0: the anchor only");
    const std::vector<double> tried{8.0}, kept{0.0};
    const RoundClassLane rejecting{tried, kept, 3U};
    // first-draft rate (0 + 2 * 0.8) / (8 + 2) = 0.16 also anchors the unobserved deeper rows
    const double p = 1.6 / 10.0;
    check(std::abs(round_class_lane_tokens(rejecting, 3U, 0.8, 2.0) - (1.0 + p + p * p + p * p * p)) < 1e-12,
          "a lane rejecting its first draft prices deeper rows at its own rate");
    const RoundClassLane short_room{tried, kept, 1U};
    check(round_class_lane_tokens(short_room, 3U, 0.8, 2.0) == round_class_lane_tokens(short_room, 1U, 0.8, 2.0),
          "a lane's structural room bounds its class");
}

std::vector<RoundClassLane> cohort(std::uint32_t width, const std::vector<double>& tried, const std::vector<double>& kept,
                                   std::uint32_t room = 3U) {
    return std::vector<RoundClassLane>(width, RoundClassLane{tried, kept, room});
}

void test_choose() {
    const std::vector<double> prose_tried{20.0, 0.0, 0.0}, prose_kept{14.0, 0.0, 0.0};
    const std::vector<double> code_tried{8.0}, code_kept{8.0}, young_tried{1.0}, young_kept{1.0};
    RoundClassPrices prices;
    const auto code = cohort(8U, code_tried, code_kept);
    const auto prose = cohort(8U, prose_tried, prose_kept);
    auto c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 1U && !c.probe && std::string(c.reason) == "class-measure", "an unquoted width measures class 1");
    prices.observe(8U, 0U, 1U, 69.9);
    // prose (first-draft rate 0.70): class 3 promises 1.49x the ids of class 1, below the 1.75x probe bound
    c = prices.choose(8U, 0U, prose, 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "prose keeps class 1 and never probes");
    // young lanes (one first-draft sample) do not probe on the prior
    c = prices.choose(8U, 0U, cohort(8U, young_tried, young_kept), 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "no probe before every lane has first-draft samples");
    // code (first-draft rate 0.96 after eight accepted drafts): class 3 promises 1.92x -> one probe
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && c.probe && std::string(c.reason) == "class-probe", "code measures class 3 once");
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "an unpriced probe is not repeated");
    prices.unprobe(8U, 0U, 3U);
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && c.probe, "a probe that could not be priced may run again");
    prices.observe(8U, 0U, 3U, 130.8);
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && !c.probe && std::abs(c.ms - 130.8) < 1e-9, "code takes the priced class 3");
    c = prices.choose(8U, 0U, prose, 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "prose keeps class 1 against the measured class 3");
    // an eviction-sized stall is not a price
    prices.observe(8U, 0U, 3U, 5000.0);
    check(std::abs(prices.quote(8U, 0U, 3U) - 130.8) < 1e-9, "outlier rounds are not learned");
    prices.observe(8U, 0U, 3U, 134.8);
    check(std::abs(prices.quote(8U, 0U, 3U) - 131.8) < 1e-9, "quotes follow the measured walls (EWMA 1/4)");
    // another context band: class 1 measured there, class 3 transfers by the ratio of class 1
    prices.observe(8U, 2U, 1U, 2.0 * 69.9);
    check(std::abs(prices.quote(8U, 2U, 3U) - 2.0 * 131.8) < 1e-9, "a band without its own quote scales a neighbour's");
    c = prices.choose(8U, 2U, code, 0.8, 2.0);
    check(c.depth == 3U && !c.probe, "a transferred quote needs no probe");
    // another width has no quote yet
    c = prices.choose(7U, 0U, cohort(7U, code_tried, code_kept), 0.8, 2.0);
    check(c.depth == 1U && std::string(c.reason) == "class-measure", "widths are priced separately");
}

// The served C8 code rounds of pi-rowsprice-t1 (N8ea): class 1 at 81.1 (cold), 73.3, 69.5 ms; the class 3 probe at
// 142.2 ms (cold) and 123-131 ms on every later 32-row round. One cold probe must not price class 3 out.
void test_cold_first_round() {
    RoundClassPrices prices;
    check(prices.quote(8U, 0U, 1U) == 0.0, "an unobserved class has no quote");
    prices.observe(8U, 0U, 1U, 81.1);
    prices.observe(8U, 0U, 1U, 73.3);
    check(std::abs(prices.quote(8U, 0U, 1U) - 73.3) < 1e-9, "a quote is the lower of its first two rounds");
    prices.observe(8U, 0U, 1U, 69.5);
    check(std::abs(prices.quote(8U, 0U, 1U) - 72.35) < 1e-9, "then it follows the EWMA (1/4)");
    const std::vector<double> young_tried{4.0}, young_kept{4.0};
    auto c = prices.choose(8U, 0U, cohort(8U, young_tried, young_kept), 0.8, 2.0);
    check(c.depth == 3U && c.probe && std::string(c.reason) == "class-probe", "code probes class 3");
    prices.observe(8U, 0U, 3U, 142.2);
    // after the probe every lane kept its three drafts: 29.4 expected ids at class 3 against 15.5 at class 1; the cold
    // probe quote (142.2 ms) loses to class 1 (72.35 ms) by 3.4 %, inside the 1.2x cold excess
    const std::vector<double> code_tried{4.0, 1.0, 1.0}, code_kept{4.0, 1.0, 1.0};
    const auto code = cohort(8U, code_tried, code_kept);
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && c.probe && std::string(c.reason) == "class-confirm", "a cold-quoted class is measured again");
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "the confirmation is not repeated before it is observed");
    prices.unprobe(8U, 0U, 3U);
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && std::string(c.reason) == "class-confirm", "an unpriced confirmation may run again");
    prices.observe(8U, 0U, 3U, 127.9);
    check(std::abs(prices.quote(8U, 0U, 3U) - 127.9) < 1e-9, "the warm round replaces the cold probe");
    c = prices.choose(8U, 0U, code, 0.8, 2.0);
    check(c.depth == 3U && !c.probe && std::string(c.reason) == "class-priced", "code takes class 3 at its warm wall");
    // prose against the same quotes: no confirmation (class 3 loses by more than the cold excess)
    RoundClassPrices other;
    other.observe(8U, 0U, 1U, 69.9);
    other.observe(8U, 0U, 1U, 69.9);
    other.observe(8U, 0U, 3U, 142.2);
    const std::vector<double> prose_tried{20.0, 1.0, 1.0}, prose_kept{14.0, 0.0, 0.0};
    c = other.choose(8U, 0U, cohort(8U, prose_tried, prose_kept), 0.8, 2.0);
    check(c.depth == 1U && !c.probe, "prose spends no confirmation round");
}

// next id from the lane's own context; a context starting at >= vocab is "prose": the fake drafter is always wrong.
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx, std::uint32_t vocab) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    return (a * 5U + 1U + static_cast<std::uint32_t>(ctx.size() % 3U)) % vocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r, std::uint32_t vocab) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        out.push_back(next_id(ctx, vocab));
        ctx.push_back(out.back());
    }
    return out;
}

// A device-drafting backend that buys verify rows after drafting (no batch verify rows): the HIP MTP cohort's shape.
// Each lane window occupies a power-of-two owner of at least 2 rows; the round wall is one pass of 16 or 32 physical
// rows plus one drafter step per depth of the deepest lane.
class ClassBackend final : public CohortBackend {
public:
    ClassBackend(std::uint32_t lanes, std::uint32_t vocab) : lanes_(lanes), vocab_(vocab), ctx_(lanes), room_(lanes) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return 8U * lanes_; }
    std::uint32_t max_positions() const override { return 4096U; }
    bool device_drafts() const override { return true; }
    bool proposes_in_round() const override { return true; }
    bool prefill_emits_first() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), vocab_); }
    PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = lanes_, .rows = lanes_, .member_rows = 1U, .burst_rows = lanes_};
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
    }
    void propose(const CohortProposal& lane, std::vector<std::uint32_t>& ids, std::vector<double>& probability) override {
        auto ctx = ctx_.at(lane.lane);
        const bool predict = ctx.front() < vocab_;
        ctx.push_back(lane.pending);
        ids.clear();
        probability.assign(lane.room, 0.9);
        for (std::uint32_t d = 0; d < lane.room; ++d) {
            const auto target = next_id(ctx, vocab_);
            ids.push_back(predict ? target : (target + 1U) % vocab_);
            ctx.push_back(ids.back());
        }
        room_.at(lane.lane) = lane.room;
        depth_ = std::max(depth_, lane.room);
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        std::size_t base = 0;
        std::uint32_t physical = 0, drafted = 0, verified = 0;
        for (const auto& g : groups) {
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c, vocab_);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            base += g.rows;
            physical += std::max(2U, std::bit_ceil(g.rows));
            drafted += room_.at(g.lane);
            verified += g.rows - 1U;
            room_.at(g.lane) = 0U;
        }
        rounds.push_back({groups.size(), drafted, verified, depth_, physical});
        if (decoder) decoder->advance_fake_clock((physical <= 16U ? 66.0 : 121.0) + 2.35 * depth_ + 1.0);
        depth_ = 0U;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        for (std::size_t g = 0; g < window_.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); }

    struct Round {
        std::size_t lanes = 0;
        std::uint32_t drafted = 0, verified = 0, depth = 0, physical = 0;
    };
    std::vector<Round> rounds;
    CohortDecoder* decoder = nullptr;

private:
    std::uint32_t lanes_, vocab_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::uint32_t> room_;
    std::uint32_t depth_ = 0U;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
};

struct Run {
    std::vector<ClassBackend::Round> rounds;
    bool ids_ok = true;
};

Run run_cohort(std::uint32_t code_lanes, std::uint32_t tokens = 96U) {
    constexpr std::uint32_t width = 8U, vocab = 97U;
    ClassBackend backend(width, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.burst_admission = true;
    cfg.prompt_group.max_members = width;
    cfg.round_arms.enabled = false;
    cfg.max_draft = 7U;
    cfg.max_draft_by_live = {7U, 3U, 3U, 3U, 3U, 3U, 3U, 3U};  // the joint 32-row budget at 8 lanes: 3 drafts
    CohortDecoder decoder(backend, cfg);
    backend.decoder = &decoder;
    decoder.set_fake_clock(1e-6);
    std::vector<CohortRequest> requests;
    for (std::uint32_t i = 0; i < width; ++i) {
        requests.push_back({i, {i < code_lanes ? i + 1U : i + vocab}, tokens, {}});
        decoder.submit(requests.back());
    }
    decoder.run();
    Run out;
    const auto results = decoder.take_finished();
    out.ids_ok = results.size() == width;
    for (const auto& result : results)
        out.ids_ok = out.ids_ok && result.error.empty() && result.ids == solo(requests.at(result.id), vocab);
    out.rounds = std::move(backend.rounds);
    return out;
}

void test_decoder_binding() {
    if (!round_class_price_enabled()) {
        std::cerr << "round class price off (STRIX_SERVE_ROUND_CLASS_PRICE=0): binding test skipped\n";
        return;
    }
    // Full-width decode rounds after admission settles and before the tail: the first decode round may share the
    // prompt step, and a round whose lanes have at most two ids left has a room of one, which no class price owns
    // (depth 0 or 1 stays with the post-draft row plan).
    const auto steady = [](const Run& run) {
        std::vector<ClassBackend::Round> rounds;
        for (std::size_t i = 1; i < run.rounds.size(); ++i)
            if (run.rounds[i].lanes == 8U) rounds.push_back(run.rounds[i]);
        rounds.resize(rounds.size() > 2U ? rounds.size() - 2U : 0U);
        return rounds;
    };
    const auto code = run_cohort(8U);
    check(code.ids_ok, "code cohort: ids equal each solo run");
    const auto code_rounds = steady(code);
    std::size_t deep = 0;
    for (const auto& r : code_rounds) {
        check(r.drafted == r.verified, "code cohort: every drafted row is verified");
        deep += r.depth == 3U && r.physical == 32U ? 1U : 0U;
    }
    check(!code_rounds.empty() && deep * 2U > code_rounds.size(), "code cohort: most rounds run the 32-row class");

    const auto prose = run_cohort(0U);
    check(prose.ids_ok, "prose cohort: ids equal each solo run");
    const auto prose_rounds = steady(prose);
    check(!prose_rounds.empty(), "prose cohort decodes at full width");
    for (const auto& r : prose_rounds) {
        check(r.drafted == r.verified, "prose cohort: every drafted row is verified");
        check(r.depth <= 1U && r.physical <= 16U, "prose cohort: one draft per lane, one 16-row pass (no probe)");
    }

    const auto mixed = run_cohort(4U);
    check(mixed.ids_ok, "mixed cohort: ids equal each solo run");
    for (const auto& r : steady(mixed)) check(r.drafted == r.verified, "mixed cohort: every drafted row is verified");
}
}  // namespace

int main() {
    test_class_depths();
    test_lane_tokens();
    test_choose();
    test_cold_first_round();
    test_decoder_binding();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort round class tests: ok\n";
    return 0;
}
