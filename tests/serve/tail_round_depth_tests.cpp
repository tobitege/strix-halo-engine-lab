// Host test of the fixed-depth tail rule (tail_round_depth.hpp) and the busy-window tail fields of the run receipt
// (cycle_receipt.hpp). Prices are shaped like a gfx1151 startup round-work table of two lanes (pass rows 4 / 8 / 16 /
// 16 for depths 1 / 2 / 4 / 7) and a live 16-row wall; only their ratios matter.

#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/tail_round_depth.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using strix::serve::choose_tail_round_depth;
using strix::serve::ProposalDepthLane;
using strix::serve::TailQuote;
using strix::serve::TailRoundPrices;
using strix::serve::TailRoundPricer;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

// A lane whose conditional acceptance is `p` at every depth, observed `n` times.
struct Lane {
    std::vector<double> tried, kept;
    Lane(double p, double n) : tried(7U, n), kept(7U, p * n) {}
    [[nodiscard]] ProposalDepthLane view() const { return {tried, kept, 7U}; }
};

constexpr std::array<TailQuote, 4> kTwoLaneQuotes{{{4U, 44.9}, {8U, 53.5}, {16U, 68.8}, {16U, 69.7}}};

}  // namespace

int main() {
    // Tail detection: the fixed shape must leave physical rows unused.
    require(!strix::serve::tail_round(8U, 7U, 64U), "a full 8-lane round is steady");
    require(strix::serve::tail_round(4U, 7U, 64U), "4 lanes leave half the round");
    require(strix::serve::tail_round(2U, 7U, 64U), "2 lanes are a tail");
    require(!strix::serve::tail_round(1U, 7U, 64U), "one lane is not a batched round");

    // Live prices: a shape is priced only after min_samples clean rounds.
    TailRoundPrices live;
    live.observe(2U, 16U, 16U, 80.0);
    require(live.ms(2U, 16U) == 0.0, "one sample is not a price");
    live.observe(2U, 16U, 16U, 83.2);
    require(std::abs(live.ms(2U, 16U) - 81.6) < 1e-9, "two samples give their mean");
    live.observe(1U, 8U, 8U, 50.0);
    require(live.ms(1U, 8U) == 0.0, "single-lane rounds are not tail prices");

    // Padding comes from the quoted pass rows; rows beyond the quotes stay raw.
    const TailRoundPricer quoted{&live, kTwoLaneQuotes, 2U};
    require(quoted.pass_rows(6U) == 8U, "6 rows run as the quoted 8-row pass");
    require(quoted.pass_rows(10U) == 16U, "10 rows run as the quoted 16-row pass");
    require(quoted.pass_rows(20U) == 20U, "rows past the quotes stay raw");
    // Without quotes the pass a raw shape ran as is learned from the live rounds.
    {
        TailRoundPrices padded;
        padded.observe(3U, 14U, 16U, 70.0);
        const TailRoundPricer learned{&padded, {}, 3U};
        require(learned.pass_rows(14U) == 16U && learned.pass_rows(12U) == 12U, "padding learned from live rounds");
    }
    require(std::abs(quoted.anchor() - 81.6 / 69.7) < 1e-9, "anchor from the widest pass that ran live");

    const std::array<std::uint32_t, 2> rooms{7U, 7U};
    // High acceptance keeps the fixed K.
    {
        const Lane a(0.95, 200.0), b(0.95, 200.0);
        const std::array<ProposalDepthLane, 2> lanes{a.view(), b.view()};
        const auto choice = choose_tail_round_depth(rooms, lanes, 7U, quoted, 0.7, 4.0);
        require(choice.depth == 7U && choice.rows == 16U, "high acceptance keeps depth 7");
    }
    // Measured tail acceptance (~3.2 tokens per lane per round at K = 7): the 8-row pass wins at depth 3.
    {
        const Lane a(0.71, 200.0), b(0.71, 200.0);
        const std::array<ProposalDepthLane, 2> lanes{a.view(), b.view()};
        const auto choice = choose_tail_round_depth(rooms, lanes, 7U, quoted, 0.7, 4.0);
        require(choice.depth == 3U && choice.rows == 8U, "low acceptance drafts depth 3 in an 8-row pass");
        require(choice.incumbent == 7U, "the fixed cap is the incumbent");
        require(choice.tokens / choice.ms > 0.0 && choice.incumbent_ms == 81.6, "incumbent priced live");
        // Once the 8-row shape ran live and stayed cheap, the choice holds on its live price.
        TailRoundPrices seen = live;
        seen.observe(2U, 8U, 8U, 55.3);
        seen.observe(2U, 8U, 8U, 55.3);
        const TailRoundPricer refined{&seen, kTwoLaneQuotes, 2U};
        const auto again = choose_tail_round_depth(rooms, lanes, 7U, refined, 0.7, 4.0);
        require(again.depth == 3U && std::abs(again.ms - 55.3) < 1e-9, "live 8-row price keeps depth 3");
        // A live 8-row wall as dear as the 16-row one returns to K.
        TailRoundPrices dear = live;
        dear.observe(2U, 8U, 8U, 81.0);
        dear.observe(2U, 8U, 8U, 81.0);
        const TailRoundPricer back{&dear, kTwoLaneQuotes, 2U};
        require(choose_tail_round_depth(rooms, lanes, 7U, back, 0.7, 4.0).depth == 7U, "a dear shallow pass keeps K");
    }
    // No price for the incumbent: the rule does not run.
    {
        const Lane a(0.5, 200.0), b(0.5, 200.0);
        const std::array<ProposalDepthLane, 2> lanes{a.view(), b.view()};
        const TailRoundPrices none;
        const TailRoundPricer unpriced{&none, {}, 2U};
        require(choose_tail_round_depth(rooms, lanes, 7U, unpriced, 0.7, 4.0).depth == 0U, "unpriced incumbent");
        // Only the incumbent priced live: nothing to compare, K stays.
        const TailRoundPricer lone{&live, {}, 2U};
        require(choose_tail_round_depth(rooms, lanes, 7U, lone, 0.7, 4.0).depth == 7U, "lone price keeps K");
    }
    // Structural rooms: a lane with no room adds its anchor only; no draftable lane means no choice.
    {
        const Lane a(0.71, 200.0), b(0.71, 200.0);
        const std::array<ProposalDepthLane, 2> lanes{a.view(), b.view()};
        const std::array<std::uint32_t, 2> none{0U, 0U};
        require(choose_tail_round_depth(none, lanes, 7U, quoted, 0.7, 4.0).depth == 0U, "no room, no choice");
        const std::array<std::uint32_t, 2> one{7U, 0U};
        const auto choice = choose_tail_round_depth(one, lanes, 7U, quoted, 0.7, 4.0);
        require(choice.depth >= 1U && choice.depth <= 7U, "one drafting lane still priced");
        const std::array<std::uint32_t, 2> short_rooms{3U, 2U};
        require(choose_tail_round_depth(short_rooms, lanes, 7U, quoted, 0.7, 4.0).incumbent == 3U,
                "rooms below the cap set the incumbent");
    }

    // Run receipt: steady (peak cohort) and tail (smaller steps after it) are reported apart from the wall.
    {
        strix::serve::RunWindow w;
        constexpr std::int64_t ms = 1000000;
        w.request(0);
        w.step(0, 140 * ms, 8U, 64U, 40U);
        w.step(140 * ms, 280 * ms, 8U, 64U, 40U);
        w.step(280 * ms, 360 * ms, 2U, 16U, 6U);
        auto r = w.close(400 * ms);
        r.steady_basis = "step_wall";
        require(std::abs(r.steady_rate() - 80.0 / 0.280) < 1e-6, "steady rate from the peak cohort");
        require(std::abs(r.tail_rate() - 6.0 / 0.080) < 1e-6, "tail rate from the smaller steps");
        require(std::abs(r.tail_share() - 120.0 / 400.0) < 1e-9, "tail share of the wall");
        const auto line = strix::serve::format_run_receipt(r, "tail_rounds=1");
        require(line.find(" steady_basis=step_wall ") != std::string::npos, "basis printed");
        require(line.find(" tail_tok_s=75.000 tail_share=0.300 ") != std::string::npos, "tail fields printed");
        strix::serve::RunReceipt plain;
        require(strix::serve::format_run_receipt(plain).find(" steady_basis=forward_only ") != std::string::npos,
                "default basis unchanged");
    }

    if (failures == 0) std::printf("tail_round_depth_tests: PASS\n");
    return failures == 0 ? 0 : 1;
}
