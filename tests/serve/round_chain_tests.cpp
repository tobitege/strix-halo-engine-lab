// Host test of STRIX_SERVE_ROUND_CHAIN (strix/serve/round_chain.hpp): the chained served round is admitted only for
// FAST/TURBO, only inside an explicit fixed-depth band, only for two or more lanes, and only once the same round
// shape repeated settle_rounds times; a shape change, a declined round or a missed successor settles again.
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/round_chain.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/spec/round_frontier.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using strix::profile::Name;
using strix::serve::FixedServeDepth;
using strix::serve::RoundChain;
using strix::serve::RoundChainGate;
using strix::session::SlotRows;
using Decision = RoundChain::Decision;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

std::vector<SlotRows> cohort(unsigned lanes, unsigned rows = 8U, unsigned first_slot = 0U) {
    std::vector<SlotRows> windows;
    for (unsigned lane = 0U; lane < lanes; ++lane) windows.push_back({first_slot + lane, rows});
    return windows;
}

void check_partial_successor() {
    using strix::spec::ResidentTapFrontier;
    using strix::spec::RoundDraftNext;
    struct Lane {
        unsigned slot, position, anchor, count;
        std::uint64_t sequence;
        std::span<const unsigned> taps;
        bool sampler = false;
    };
    constexpr auto missing = std::numeric_limits<std::uint32_t>::max();
    const std::array taps{11U}, moved_taps{11U};
    const std::array prior{
        Lane{2U, 30U, 10U, 7U, 1U, taps}, Lane{0U, 30U, 10U, 7U, 1U, taps},
        Lane{1U, 30U, 10U, 7U, 1U, taps}, Lane{3U, 30U, 10U, 7U, 1U, taps},
        Lane{4U, 30U, 10U, 7U, 1U, taps}, Lane{5U, 30U, 10U, 7U, 1U, taps},
        Lane{6U, 30U, 10U, 7U, 1U, taps}, Lane{7U, 30U, 10U, 7U, 1U, taps},
        Lane{8U, 30U, 10U, 7U, 1U, taps}, Lane{9U, 30U, 10U, 7U, 1U, taps},
        Lane{10U, 30U, 10U, 7U, 1U, taps}};
    const std::array grants{
        Lane{0U, 33U, 20U, 7U, 1U, taps}, Lane{1U, 33U, 20U, 7U, 2U, taps},  // re-lease
        Lane{11U, 33U, 20U, 7U, 1U, taps}, Lane{2U, 33U, 20U, 7U, 1U, taps},  // new slot, reordered hit
        Lane{3U, 33U, 20U, 7U, 1U, taps},   // stopped
        Lane{4U, 34U, 20U, 7U, 1U, taps},   // position drift
        Lane{5U, 33U, 21U, 7U, 1U, taps},   // different bonus
        Lane{6U, 33U, 20U, 4U, 1U, taps},   // shorter grant
        Lane{7U, 33U, 20U, 7U, 1U, moved_taps},
        Lane{8U, 33U, 20U, 7U, 1U, taps, true},
        Lane{9U, 33U, 20U, 7U, 1U, taps}};  // failed proposal readback, slot 10 left
    std::array<RoundDraftNext, prior.size()> prepared{};
    std::array<ResidentTapFrontier, prior.size() + 1U> frontiers{};
    std::array<std::uint32_t, frontiers.size()> by_slot{};
    by_slot.fill(missing);
    for (std::uint32_t i = 0; i < prior.size(); ++i) {
        const auto slot = prior[i].slot;
        by_slot[slot] = i;
        prepared[i] = {{}, {1U, 33U, 20U, 7U, slot != 3U}, slot};
        frontiers[slot].bind(1U, 30U);
        frontiers[slot].publish(30U);
    }
    std::vector<std::size_t> foreground;
    std::vector<std::uint32_t> read;
    strix::spec::reconcile_host_round_drafts(std::span<const Lane>(grants), std::span<const Lane>(prior), prepared,
        by_slot, foreground, [&](std::size_t i, std::uint32_t index) {
            read.push_back(index);
            if (grants[i].slot == 9U) return false;
            frontiers[grants[i].slot].publish(grants[i].position);
            return true;
        }, [&](unsigned slot) { frontiers[slot].reset(); });
    require(read == std::vector<std::uint32_t>{1U, 0U, 9U}, "prepared proposals gathered by slot");
    require(foreground == std::vector<std::size_t>{1U, 2U, 4U, 5U, 6U, 7U, 8U, 9U, 10U},
            "foreground only drafts missed or new grants");
    for (std::size_t slot = 0; slot < frontiers.size(); ++slot)
        require(frontiers[slot].position(1U) == (slot == 0U || slot == 2U ? 33U : 0U),
                "only hit lanes retain their advanced frontier");
}

// The band rule is FixedServeDepth's (one K + 1 everywhere).
static_assert(RoundChain::fixed_lane_rows == FixedServeDepth::depth + 1U);
static_assert(RoundChain::every_width == FixedServeDepth::every_width);
static_assert(RoundChain::in_band(64U, 512U) == FixedServeDepth::in_band(64U, 512U));
static_assert(RoundChain::in_band(65U, 512U) == FixedServeDepth::in_band(65U, 512U));
static_assert(RoundChain::in_band(2U, 0U) == FixedServeDepth::in_band(2U, 0U));
static_assert(RoundChain::in_band(4096U, RoundChain::every_width));

// Static decisions.
static_assert(RoundChainGate().bound() == Decision::off);
static_assert(RoundChainGate(false, Name::turbo, false, 512U).bound() == Decision::off);
static_assert(RoundChainGate(true, Name::standard, false, 512U).bound() == Decision::tier);
static_assert(RoundChainGate(true, Name::quality, false, 512U).bound() == Decision::tier);
static_assert(RoundChainGate(true, Name::turbo, true, 512U).bound() == Decision::wide_bound);
static_assert(RoundChainGate(true, Name::fast, false, 0U).bound() == Decision::not_fixed_depth);
static_assert(RoundChainGate(true, Name::fast, false, 512U).active());
static_assert(RoundChainGate(true, Name::turbo, false, RoundChain::every_width).active());

}  // namespace

int main() {
    require(!RoundChain::requested(), "default off");
    require(FixedServeDepth::setting_band("512") == 512U && FixedServeDepth::setting_band(nullptr) == 0U,
            "explicit band only");
    check_partial_successor();

    // Off: every round declines and nothing is counted as chained.
    {
        RoundChainGate gate(false, Name::turbo, false, 512U);
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 8U; ++round) require(gate.observe(c8) == Decision::off, "off declines");
        require(gate.counters().chained == 0U && gate.counters().rounds == 8U, "off counters");
    }
    // C8 settled: rounds 1, 2 unsettled, round 3 onward chained; one stretch.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        const auto c8 = cohort(8U);
        require(gate.observe(c8) == Decision::unsettled, "round 1 unsettled");
        require(gate.observe(c8) == Decision::unsettled, "round 2 unsettled");
        for (unsigned round = 0U; round < 20U; ++round) {
            require(gate.observe(c8) == Decision::chain, "settled round chains");
            gate.prepared(true);
            gate.launched();
            gate.settle_successor(true);
        }
        const auto& counters = gate.counters();
        require(counters.rounds == 22U && counters.chained == 20U && counters.prepared == 20U &&
                counters.reused == 20U && counters.missed == 0U && counters.shapes == 1U, "C8 counters");
        require(counters.declined[static_cast<unsigned>(Decision::unsettled)] == 2U, "two settling rounds");
    }
    // Admission ramp (one lane joins per round) never settles: the two-submission round is kept.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        for (unsigned lanes = 2U; lanes <= 64U; ++lanes)
            require(gate.observe(cohort(lanes)) == Decision::unsettled, "ramp stays unsettled");
        require(gate.counters().chained == 0U && gate.counters().shapes == 0U, "ramp never chains");
        // The full cohort then settles in settle_rounds rounds.
        const auto c64 = cohort(64U);
        require(gate.observe(c64) == Decision::unsettled, "C64 second round");  // first was the last ramp round
        require(gate.observe(c64) == Decision::chain, "C64 third round chains");
        require(gate.counters().shapes == 1U, "C64 one stretch");
    }
    // A lane whose window shrinks (its last tokens), a lane that leaves and a slot swap each change the shape.
    {
        RoundChainGate gate(true, Name::fast, false, 512U);
        auto c4 = cohort(4U);
        for (unsigned round = 0U; round < 3U; ++round) (void)gate.observe(c4);
        require(gate.observe(c4) == Decision::chain, "settled before the change");
        c4[2].rows = 5U;
        for (unsigned round = 0U; round < 4U; ++round)
            require(gate.observe(c4) == Decision::not_fixed_depth, "a shorter window is not a fixed-depth round");
        c4[2].rows = 8U;
        require(gate.observe(c4) == Decision::unsettled, "back to K + 1 rows settles again");
        require(gate.observe(c4) == Decision::unsettled, "second round");
        require(gate.observe(c4) == Decision::chain, "third round chains");
        c4.pop_back();
        require(gate.observe(c4) == Decision::unsettled, "a lane left");
        require(gate.observe(cohort(3U, 1U)) == Decision::not_fixed_depth, "plain rounds never settle");
        auto swapped = c4;
        std::swap(swapped[0], swapped[1]);
        require(RoundChain::shape(swapped) != RoundChain::shape(c4), "order is part of the shape");
        require(RoundChain::shape(cohort(4U, 8U, 1U)) != RoundChain::shape(cohort(4U)), "slots are part of the shape");
        require(gate.counters().shapes == 2U, "two settled stretches");
    }
    // Outside the band (65 lanes at 512 rows), a single lane, and a missed successor.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        const auto c65 = cohort(65U);
        for (unsigned round = 0U; round < 5U; ++round)
            require(gate.observe(c65) == Decision::not_fixed_depth, "wider than the band keeps the price");
        const auto c1 = cohort(1U);
        for (unsigned round = 0U; round < 5U; ++round)
            require(gate.observe(c1) == Decision::single_lane, "one lane is the singleton route");
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 2U; ++round) (void)gate.observe(c8);
        require(gate.observe(c8) == Decision::chain, "C8 chains");
        gate.prepared(true);
        gate.launched();
        gate.settle_successor(false);
        require(gate.observe(c8) == Decision::unsettled, "a miss settles again");
        require(gate.observe(c8) == Decision::unsettled, "second round after the miss");
        require(gate.observe(c8) == Decision::chain, "chains again");
        // A declined round between two equal shapes breaks the stretch.
        (void)gate.observe(c1);
        require(gate.observe(c8) == Decision::unsettled, "a declined round breaks the stretch");
        require(gate.counters().missed == 1U && gate.counters().shapes == 2U, "miss counters");
    }
    // Drain without a grant. Repeated settlement and a prepared-only tail cannot add misses.
    {
        RoundChainGate gate(true, Name::fast, false, 512U, 1U);
        require(gate.observe(cohort(4U)) == Decision::chain, "drain fixture chains");
        gate.prepared(true);
        gate.settle_successor(false);
        require(gate.counters().missed == 0U, "a tail that never launched cannot miss");
        gate.launched();
        require(gate.successor_pending(), "launched successor awaits a grant");
        gate.settle_successor(false);
        gate.settle_successor(false);
        gate.settle_successor(true);
        const auto& counters = gate.counters();
        require(!gate.successor_pending() && counters.launched == 1U && counters.reused == 0U &&
                counters.missed == 1U, "a dropped successor is one miss");
    }
    // A backend that keeps one host-fed full-step binding per width declines.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U, RoundChain::settle_rounds, false);
        require(gate.bound() == Decision::backend && gate.observe(cohort(8U)) == Decision::backend, "backend declines");
    }
    // Every width ("1"): any width is in band. settle 1 chains from the first round.
    {
        RoundChainGate gate(true, Name::turbo, false, RoundChain::every_width, 1U);
        require(gate.observe(cohort(128U)) == Decision::chain, "settle 1 chains at once");
    }
    // Receipts.
    {
        RoundChainGate on(true, Name::turbo, false, 512U);
        require(on.startup_receipt() == "strix-round-chain/v1 state=on reason=none settle_rounds=3 band_rows=512",
                "startup receipt on");
        RoundChainGate off(true, Name::turbo, false, 0U);
        require(off.startup_receipt() ==
                    "strix-round-chain/v1 state=off reason=not-fixed-depth settle_rounds=3 band_rows=0",
                "startup receipt off");
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 4U; ++round) (void)on.observe(c8);
        on.prepared(true);
        on.launched();
        on.settle_successor(true);
        require(on.final_receipt() == "strix-round-chain/v1 rounds=4 chained=2 prepared=1 launched=1 reused=1 missed=0 "
                                      "stretches=1 unsettled=2 not_fixed_depth=0 single_lane=0 resident=0 kept=0 "
                                      "slot_free=0",
                "final receipt");
        // Window receipts: the first window holds everything so far, the next one only its own rounds; the
        // final (destructor) receipt keeps the process totals.
        require(on.window_receipt() == "strix-round-chain/v1 scope=window rounds=4 chained=2 prepared=1 launched=1 "
                                       "reused=1 missed=0 stretches=1 unsettled=2 not_fixed_depth=0 single_lane=0 "
                                       "resident=0 kept=0 slot_free=0",
                "first window receipt");
        require(on.window_receipt() == "strix-round-chain/v1 scope=window rounds=0 chained=0 prepared=0 launched=0 "
                                       "reused=0 missed=0 stretches=0 unsettled=0 not_fixed_depth=0 single_lane=0 "
                                       "resident=0 kept=0 slot_free=0",
                "empty window receipt");
        (void)on.observe(c8);
        require(on.window_receipt().find(" scope=window rounds=1 chained=1 ") != std::string::npos,
                "second window counts its own round");
        require(on.final_receipt().find("strix-round-chain/v1 rounds=5 chained=3 ") == 0, "totals unchanged");
    }
    // would_chain is observe() without the state change: it answers what the next observe of the same windows returns.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 6U; ++round) {
            const bool peek = gate.would_chain(c8);
            require(peek == (gate.observe(c8) == Decision::chain), "peek matches observe");
        }
        require(!gate.would_chain(cohort(8U, 4U)) && !gate.would_chain(cohort(1U)), "peek declines unfixed shapes");
        require(!gate.would_chain(cohort(8U, 8U, 16U)), "slot-keyed: another lane set is a new shape");
        RoundChainGate off(false, Name::turbo, false, 512U);
        require(!off.would_chain(c8), "peek off");
    }
    // Slot-free programs: once the successor binds no slot, the gate settles on lane count and rows. A lane that
    // ends and one that joins at the same width keep the chain, and a miss keeps the settled shape.
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 3U; ++round) (void)gate.observe(c8);
        gate.prepared(true);
        gate.bind_slot_free(true);  // learnt from the first successor: settles again on the program shape
        require(gate.slot_free(), "slot free bound");
        require(gate.observe(c8) == Decision::unsettled, "slot-free settles once");
        (void)gate.observe(c8);
        require(gate.observe(c8) == Decision::chain, "slot-free settled");
        auto moved = c8;
        moved[3].slot = 40U;  // lane 3 ended, a new request took slot 40
        require(gate.would_chain(moved) && gate.observe(moved) == Decision::chain, "same width chains across lanes");
        gate.launched();
        gate.settle_successor(false);
        require(gate.counters().kept == 1U, "miss kept the shape");
        require(gate.observe(moved) == Decision::chain, "chain continues after a slot-free miss");
        require(gate.observe(cohort(7U)) == Decision::unsettled, "another lane count settles again");
        gate.resident_admitted();
        require(gate.counters().resident == 1U, "resident counted");
        gate.launched_resident();
        require(!gate.successor_pending(), "a resident successor waits for no grant");
        gate.bind_slot_free(false);
        require(!gate.slot_free() && gate.observe(moved) == Decision::unsettled, "slot-keyed again settles");
        const auto receipt = gate.final_receipt();
        require(receipt.find(" resident=1 kept=1 slot_free=0") != std::string::npos, "receipt tail");
    }
    // Slot-keyed miss still settles again (unchanged rule).
    {
        RoundChainGate gate(true, Name::turbo, false, 512U);
        const auto c8 = cohort(8U);
        for (unsigned round = 0U; round < 3U; ++round) (void)gate.observe(c8);
        gate.launched();
        gate.settle_successor(false);
        require(gate.counters().kept == 0U && gate.observe(c8) == Decision::unsettled, "slot-keyed miss settles again");
    }
    if (failures == 0) std::printf("round chain tests PASS\n");
    return failures == 0 ? 0 : 1;
}
