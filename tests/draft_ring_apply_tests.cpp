// Device-planned lagged round N+1 (strix/spec/draft_input_ring.hpp: apply_draft_ring_lane, the body of
// serve::ApplyDraftRingRows; STRIX_SPEC_LAGGED_COMMIT). The host plans round N+1 before it reads round N: placeholder
// tokens, each window at its head's full-acceptance frontier, a grant per lane (lease, planned start, depth). The
// table the apply leaves must equal, bitwise, the N+1 inputs the host builds after reading N (tokens = bonus +
// chained drafts, positions = committed + keep_N), over random partial keeps, EOS stops, proposal failures,
// admit/evict and forced fallback lanes; a lane that does not qualify keeps its planned rows and sets fallback.
#include "strix/spec/draft_input_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

namespace spec = strix::spec;
constexpr unsigned kVocab = 40U;
constexpr unsigned kStride = 6U;  // drafter max_drafts
constexpr unsigned kSlots = 6U;
constexpr std::uint32_t kPlaceholder = 0xDEADU;

struct Pick {
    std::uint32_t token;
    unsigned failure;
};

struct Row {
    std::uint32_t token, position, slot, flags;
};

// Host form of serve::DraftWindowPicks.
struct HostWindow {
    const unsigned* picks;
    const unsigned* starts;
    const unsigned* keeps;
    const Pick* drafts;
    unsigned operator()(unsigned row) const { return picks[row]; }
    unsigned window_start(unsigned lane) const { return starts[lane]; }
    unsigned window_keep(unsigned lane) const { return keeps[lane]; }
    unsigned draft(unsigned lane, unsigned i) const {
        if (i >= kStride) return kVocab;
        const auto& pick = drafts[std::size_t{lane} * kStride + i];
        return pick.failure != 0U ? kVocab : pick.token;
    }
};

int failures = 0;
void check(bool ok, const char* what, unsigned round, unsigned lane) {
    if (ok) return;
    if (++failures < 20) std::fprintf(stderr, "FAIL %s round=%u lane=%u\n", what, round, lane);
}

}  // namespace

int main() {
    std::mt19937 rng(20261205U);
    const auto uniform = [&](unsigned lo, unsigned hi) { return std::uniform_int_distribution<unsigned>(lo, hi)(rng); };
    std::vector<spec::DraftRingEntry> storage(std::size_t{spec::kDraftRingDepth} * kSlots);
    std::uint32_t head = 0U;
    const spec::DraftRingView ring{storage.data(), &head, kSlots};
    std::vector<std::uint64_t> lease(kSlots, 1U);
    std::vector<bool> admitted(kSlots, true);
    std::vector<std::uint32_t> committed(kSlots, 3U);
    std::uint16_t taps[4]{};
    unsigned taken_lanes = 0U, fallback_lanes = 0U, partial = 0U, evicted = 0U, forced = 0U, eos = 0U;

    for (unsigned round = 0; round < 6000U; ++round) {
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            if (uniform(0U, 9U) != 0U) continue;
            admitted[slot] = !admitted[slot];
            if (admitted[slot]) {
                ++lease[slot];
                committed[slot] = uniform(0U, 20U);
            }
        }
        std::vector<unsigned> slots;
        for (unsigned slot = 0; slot < kSlots; ++slot)
            if (admitted[slot]) slots.push_back(slot);
        if (slots.empty()) continue;
        std::shuffle(slots.begin(), slots.end(), rng);

        // Round N: windows staged at each lane's committed rows.
        const auto windows = static_cast<unsigned>(slots.size());
        std::vector<unsigned> starts(windows + 1U, 0U), ids, top, keep(windows), usable(windows);
        std::vector<std::vector<unsigned>> stops(windows);
        std::vector<spec::RoundDraftSeed> seeds(windows);
        for (unsigned w = 0; w < windows; ++w) {
            const unsigned rows = uniform(1U, 7U);
            starts[w + 1U] = starts[w] + rows;
            for (unsigned r = 0; r < rows; ++r) {
                ids.push_back(uniform(0U, kVocab - 1U));
                top.push_back(uniform(0U, 30U) == 0U ? kVocab + 3U : uniform(0U, kVocab - 1U));
            }
            for (unsigned r = 0; r + 1U < rows; ++r)
                if (uniform(0U, 4U) != 0U) ids[starts[w] + r + 1U] = top[starts[w] + r];
            if (uniform(0U, 2U) == 0U) stops[w].push_back(uniform(0U, kVocab - 1U));  // EOS
            usable[w] = uniform(0U, 5U) == 0U ? uniform(1U, rows) : rows;
            const auto slot = slots[w];
            seeds[w] = {{taps, committed[slot], 0U, committed[slot], ids[starts[w]]},
                        {lease[slot], committed[slot], ids[starts[w]], uniform(1U, kStride + 2U), false},
                        4096U, starts[w], rows, w, slot};
        }
        const auto lanes = windows;
        for (unsigned w = 0; w < windows; ++w) {  // device greedy prefix
            auto row = starts[w] + 1U;
            const auto end = starts[w] + usable[w];
            for (; row < end; ++row) {
                const auto pick = top[row - 1U];
                if (ids[row] != pick || std::ranges::find(stops[w], pick) != stops[w].end()) break;
            }
            keep[w] = row - starts[w];
        }
        std::vector<spec::RoundDraftNext> next(lanes);
        for (unsigned lane = 0; lane < lanes; ++lane) {  // device frontier advance
            const auto& seed = seeds[lane];
            const auto accepted = usable[seed.window] != seed.width ? 0U : keep[seed.window];
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : kVocab;
            const bool stopped = std::ranges::find(stops[seed.window], id) != stops[seed.window].end();
            next[lane] = spec::advance_round_draft(seed, accepted, id, stopped, kVocab);
        }
        std::vector<Pick> drafts(std::size_t{lanes} * kStride);
        for (auto& pick : drafts)
            pick = {uniform(0U, 12U) == 0U ? kVocab + 1U : uniform(0U, kVocab - 1U), uniform(0U, 15U) == 0U ? 1U : 0U};
        const HostWindow window{top.data(), starts.data(), keep.data(), drafts.data()};
        const spec::WriteDraftRing<HostWindow> write{seeds.data(), next.data(), window, ring, kVocab, lanes};
        for (unsigned lane = 0; lane < lanes; ++lane) write(lane);
        spec::AdvanceDraftRingHead{&head}(0U);

        // Admit / evict between N's submission and N+1's plan: the new admission's lease differs.
        std::vector<std::uint64_t> plan_lease(lease);
        for (unsigned w = 0; w < windows; ++w)
            if (uniform(0U, 11U) == 0U) ++plan_lease[slots[w]];
        // A forced fallback: the device entry is not ready (a dropped or unwritten lane).
        const unsigned forced_lane = uniform(0U, 7U) == 0U ? uniform(0U, windows - 1U) : windows;
        if (forced_lane < windows) ring.at(slots[forced_lane], head - 1U).next.frontier.ready = false;

        // Round N+1 planned before N is read: every window at the head's full-acceptance frontier, placeholders.
        std::vector<std::uint32_t> plan_starts(lanes + 1U, 0U), plan_slots(lanes), plan_rows(lanes);
        std::vector<spec::DraftRingGrant> grants(lanes);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto slot = slots[lane];
            plan_rows[lane] = uniform(1U, 6U);
            plan_starts[lane + 1U] = plan_starts[lane] + plan_rows[lane];
            plan_slots[lane] = slot;
            grants[lane] = spec::make_draft_ring_grant(plan_lease[slot], committed[slot] + seeds[lane].width,
                                                       plan_rows[lane]);
        }
        const unsigned capacity = plan_starts[lanes] + uniform(0U, 2U);
        std::vector<Row> table(capacity);
        for (unsigned lane = 0; lane < lanes; ++lane)
            for (unsigned i = 0; i < plan_rows[lane]; ++i)
                table[plan_starts[lane] + i] = {kPlaceholder, grants[lane].start + i, slots[lane], 0U};
        const auto planned = table;
        std::vector<std::uint32_t> fallback(lanes, 0U);
        for (unsigned lane = 0; lane < lanes; ++lane)
            if (!spec::apply_draft_ring_lane(table.data(), plan_starts.data(), plan_slots.data(), grants.data(), ring,
                                             lane, capacity))
                fallback[lane] = 1U;

        // Host-built N+1 inputs after reading N's reply (synchronous path).
        std::vector<std::span<const unsigned>> stop_spans(stops.begin(), stops.end());
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& seed = seeds[lane];
            const auto expected = spec::expect_draft_ring_next(seed, top, keep, usable, stop_spans[seed.window], kVocab);
            std::uint32_t host_ids[strix::exec::kResidentDraftVerifyRows]{};
            const auto draft_of = [&](unsigned i) { return window.draft(lane, i); };
            const auto count = spec::expect_draft_ring_ids(expected, draft_of, kVocab, host_ids);
            const unsigned rows = plan_rows[lane];
            const auto host_start = std::uint64_t{committed[seed.slot]} + keep[seed.window];
            const bool full_keep = expected.frontier.ready && keep[seed.window] == seed.width;
            const bool qualifies = full_keep && lane != forced_lane && plan_lease[seed.slot] == lease[seed.slot] &&
                                   count >= rows;
            if (expected.frontier.ready && keep[seed.window] != seed.width) ++partial;
            if (!expected.frontier.ready && keep[seed.window] != 0U && usable[seed.window] == seed.width) ++eos;
            if (plan_lease[seed.slot] != lease[seed.slot]) ++evicted;
            if (lane == forced_lane) ++forced;
            check((fallback[lane] == 0U) == qualifies, "take iff the host builds the same window", round, lane);
            const auto* got = table.data() + plan_starts[lane];
            const auto* was = planned.data() + plan_starts[lane];
            if (fallback[lane] == 0U) {
                ++taken_lanes;
                for (unsigned i = 0; i < rows; ++i) {
                    check(got[i].token == host_ids[i], "token == host-built", round, lane);
                    check(got[i].position == host_start + i, "position == committed + keep_N + i", round, lane);
                    check(got[i].position == was[i].position, "position == planned frontier", round, lane);
                    check(got[i].slot == was[i].slot && got[i].flags == was[i].flags, "other fields kept", round,
                          lane);
                }
                const auto* entry = spec::newest_draft_ring_entry(ring, seed.slot);
                check(spec::draft_ring_start_matches(*entry, committed[seed.slot], false), "shared start helper",
                      round, lane);
            } else {
                ++fallback_lanes;
                for (unsigned i = 0; i < rows; ++i)
                    check(got[i].token == was[i].token && got[i].position == was[i].position,
                          "fallback lane keeps its planned rows", round, lane);
            }
        }
        // Commit round N on the host (the head commits keep rows).
        for (unsigned w = 0; w < windows; ++w) {
            const auto accepted = usable[w] == seeds[w].width ? keep[w] : 0U;
            committed[slots[w]] += accepted;
        }
    }

    // Guards: non-monotone starts and a window past the table capacity fall back.
    {
        std::uint32_t one_head = 0U;
        std::vector<spec::DraftRingEntry> one(std::size_t{spec::kDraftRingDepth});
        const spec::DraftRingView view{one.data(), &one_head, 1U};
        spec::DraftRingEntry entry{};
        entry.next.frontier = {7U, 12U, 5U, 3U, true};
        entry.keep = 2U;
        entry.bonus = 5U;
        entry.usable = 3U;
        entry.ids[0] = 5U;
        entry.ids[1] = 6U;
        entry.ids[2] = 7U;
        view.at(0U, 0U) = entry;
        one_head = 1U;
        const std::uint32_t slot0 = 0U;
        const spec::DraftRingGrant grant = spec::make_draft_ring_grant(7U, 12U, 3U);
        std::vector<Row> rows(3U);
        const std::uint32_t good[2]{0U, 3U}, reversed[2]{3U, 0U};
        check(spec::apply_draft_ring_lane(rows.data(), good, &slot0, &grant, view, 0U, 3U), "guard: take", 0U, 0U);
        check(rows[2].token == 7U && rows[2].position == 14U, "guard: rows", 0U, 0U);
        check(!spec::apply_draft_ring_lane(rows.data(), reversed, &slot0, &grant, view, 0U, 3U), "guard: order", 0U,
              0U);
        check(!spec::apply_draft_ring_lane(rows.data(), good, &slot0, &grant, view, 0U, 2U), "guard: capacity", 0U, 0U);
        const spec::DraftRingGrant moved = spec::make_draft_ring_grant(7U, 13U, 3U);
        check(!spec::apply_draft_ring_lane(rows.data(), good, &slot0, &moved, view, 0U, 3U), "guard: start", 0U, 0U);
        one_head = 0U;
        check(!spec::apply_draft_ring_lane(rows.data(), good, &slot0, &grant, view, 0U, 3U), "guard: empty ring", 0U,
              0U);
    }

    std::printf("draft ring apply: taken=%u fallback=%u partial_keep=%u eos=%u evicted=%u forced=%u failures=%d\n",
                taken_lanes, fallback_lanes, partial, eos, evicted, forced, failures);
    if (taken_lanes == 0U || fallback_lanes == 0U || partial == 0U || evicted == 0U || forced == 0U || eos == 0U)
        failures += 1;
    return failures == 0 ? 0 : 1;
}
