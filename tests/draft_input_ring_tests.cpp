// Drafter input ring (strix/spec/draft_input_ring.hpp, STRIX_SPEC_LAGGED_COMMIT). Random windows, keeps, usable
// rows, EOS stops, proposal failures and admit/evict: the ring entry written from the device greedy prefix, the
// device frontier advance and the chained drafts equals, bitwise, the inputs the host derives after reading the
// round (the drafter's observe of the reply followed by finish_resident_inputs' reset of a not fully usable lane, and
// the packing of anchor + chained drafts). A stale entry of an evicted slot never matches a new admission's take,
// and a corrupted entry fails the host reconcile.
#include "strix/spec/draft_input_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

namespace {

namespace spec = strix::spec;
constexpr unsigned kVocab = 40U;
constexpr unsigned kStride = 6U;  // drafter max_drafts
constexpr unsigned kSlots = 6U;

struct Pick {
    std::uint32_t token;
    unsigned failure;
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

bool same_next(const spec::RoundDraftNext& a, const spec::RoundDraftNext& b) {
    return spec::same_round_draft_next(a, b);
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
    std::vector<std::uint32_t> position(kSlots, 3U);
    std::uint16_t taps[4]{};
    unsigned ready_lanes = 0U, stale_checks = 0U, corrupt_checks = 0U;
    unsigned id_checks = 0U, consumer_takes = 0U, consumer_fallbacks = 0U;

    for (unsigned round = 0; round < 4000U; ++round) {
        // Admit / evict: an evicted slot readmits with a new lease (sequence) and position.
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            if (uniform(0U, 9U) != 0U) continue;
            admitted[slot] = !admitted[slot];
            if (admitted[slot]) {
                ++lease[slot];
                position[slot] = uniform(0U, 20U);
            }
        }
        std::vector<unsigned> slots;
        for (unsigned slot = 0; slot < kSlots; ++slot)
            if (admitted[slot]) slots.push_back(slot);
        if (slots.empty()) continue;
        std::shuffle(slots.begin(), slots.end(), rng);

        const auto windows = static_cast<unsigned>(slots.size());
        std::vector<unsigned> starts(windows + 1U, 0U), ids, top, keep(windows), usable(windows);
        std::vector<std::vector<unsigned>> stops(windows);
        std::vector<spec::RoundDraftSeed> seeds(windows);
        for (unsigned w = 0; w < windows; ++w) {
            const unsigned rows = uniform(1U, 7U);
            starts[w + 1U] = starts[w] + rows;
            for (unsigned r = 0; r < rows; ++r) {
                ids.push_back(uniform(0U, kVocab - 1U));
                // Mostly agree with the next draft row so long prefixes occur; sometimes an out-of-vocabulary pick.
                top.push_back(uniform(0U, 30U) == 0U ? kVocab + 3U : uniform(0U, kVocab - 1U));
            }
            for (unsigned r = 0; r + 1U < rows; ++r)
                if (uniform(0U, 3U) != 0U) ids[starts[w] + r + 1U] = top[starts[w] + r];
            if (uniform(0U, 2U) == 0U) stops[w].push_back(uniform(0U, kVocab - 1U));  // EOS
            usable[w] = uniform(0U, 4U) == 0U ? uniform(1U, rows) : rows;
            const auto slot = slots[w];
            const unsigned tap_limit = uniform(0U, 5U) == 0U ? uniform(0U, 8U) : 4096U;
            seeds[w] = {{taps, position[slot], 0U, position[slot], ids[starts[w]]},
                        {lease[slot], position[slot], ids[starts[w]], uniform(1U, kStride + 2U), false},
                        tap_limit, starts[w], rows, w, slot};
        }
        // Padding lane of a wide round (width 0).
        if (uniform(0U, 4U) == 0U) seeds.push_back({{}, {}, 0U, 0U, 0U, 0U, slots.front()});
        const auto lanes = static_cast<unsigned>(seeds.size());

        // Device greedy prefix (core::GreedyPrefixTransform with the resident table and usable rows).
        for (unsigned w = 0; w < windows; ++w) {
            auto row = starts[w] + 1U;
            const auto end = starts[w] + usable[w];
            for (; row < end; ++row) {
                const auto pick = top[row - 1U];
                if (ids[row] != pick) break;
                if (std::ranges::find(stops[w], pick) != stops[w].end()) break;
            }
            keep[w] = row - starts[w];
        }
        // Device frontier advance (serve::AdvanceRoundDrafts with resident usable rows).
        std::vector<spec::RoundDraftNext> next(lanes);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& seed = seeds[lane];
            if (seed.width == 0U) {
                next[lane] = {{}, {}, seed.slot};
                continue;
            }
            const auto accepted = usable[seed.window] != seed.width ? 0U : keep[seed.window];
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : kVocab;
            bool stopped = false;
            for (const auto stop : stops[seed.window]) stopped = stopped || id == stop;
            next[lane] = spec::advance_round_draft(seed, accepted, id, stopped, kVocab);
        }
        // Chained drafts of the next round, with proposal failures.
        std::vector<Pick> drafts(std::size_t{lanes} * kStride);
        for (auto& pick : drafts)
            pick = {uniform(0U, 12U) == 0U ? kVocab + 1U : uniform(0U, kVocab - 1U), uniform(0U, 15U) == 0U ? 1U : 0U};

        const HostWindow window{top.data(), starts.data(), keep.data(), drafts.data()};
        const spec::WriteDraftRing<HostWindow> write{seeds.data(), next.data(), window, ring, kVocab, lanes};
        for (unsigned lane = 0; lane < lanes; ++lane) write(lane);
        spec::AdvanceDraftRingHead{&head}(0U);

        std::vector<std::span<const unsigned>> stop_spans(stops.begin(), stops.end());
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& seed = seeds[lane];
            if (seed.width == 0U) continue;
            auto& entry = ring.at(seed.slot, head - 1U);
            // Host after reading round N: observe of the reply, then finish_resident_inputs' reset.
            const auto accepted = usable[seed.window] == seed.width ? keep[seed.window] : 0U;
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : kVocab;
            const bool stopped = std::ranges::find(stops[seed.window], id) != stops[seed.window].end();
            auto host = spec::advance_round_draft(seed, accepted, id, stopped, kVocab);
            if (usable[seed.window] != seed.width) host.frontier.ready = false;
            const auto expected = spec::expect_draft_ring_next(seed, top, keep, usable, stop_spans[seed.window], kVocab);
            check(same_next(host, expected), "expect == host finish", round, lane);
            check(entry.next.frontier.ready == host.frontier.ready, "ready == host ready", round, lane);
            check(entry.keep == keep[seed.window], "keep", round, lane);
            check(spec::reconcile_draft_ring(entry, expected, keep[seed.window], kVocab), "reconcile", round, lane);
            {
                std::uint32_t host_ids[strix::exec::kResidentDraftVerifyRows]{};
                const auto draft_of = [&](unsigned i) {
                    if (i >= kStride) return kVocab;
                    const auto& pick = drafts[std::size_t{lane} * kStride + i];
                    return pick.failure != 0U ? kVocab : pick.token;
                };
                const auto count = spec::expect_draft_ring_ids(host, draft_of, kVocab, host_ids);
                check(spec::reconcile_draft_ring(entry, expected, keep[seed.window], kVocab,
                                                 std::span<const std::uint32_t>(host_ids, count)),
                      "reconcile ids", round, lane);
                if (host.frontier.ready && count > 1U) {
                    auto bad = entry;
                    bad.ids[uniform(1U, count - 1U)] ^= 1U;
                    check(!spec::reconcile_draft_ring(bad, expected, keep[seed.window], kVocab,
                                                      std::span<const std::uint32_t>(host_ids, count)),
                          "corrupt chained id", round, lane);
                    auto shortened = entry;
                    --shortened.usable;
                    check(!spec::reconcile_draft_ring(shortened, expected, keep[seed.window], kVocab,
                                                      std::span<const std::uint32_t>(host_ids, count)),
                          "corrupt usable", round, lane);
                    auto oov = entry;
                    oov.ids[count - 1U] = kVocab + 2U;
                    check(!spec::reconcile_draft_ring(oov, expected, keep[seed.window], kVocab), "oov chained id",
                          round, lane);
                    ++id_checks;
                }
            }
            // Consumer: lagged round N+1 from the ring vs the host-built N+1 inputs (start = committed + keep,
            // tokens = bonus + chained drafts), bitwise, over random window rows. `committed` is the lane's committed
            // rows before N's head commits; the start is the entry's own frontier, so a consumer that runs before or
            // after the head's commit (committed + keep) gets the same start.
            {
                const std::uint32_t committed = position[seed.slot];
                const unsigned depth = host.frontier.depth;
                const unsigned rows = uniform(1U, 8U);
                const spec::RoundFrontier grant{lease[seed.slot], host.frontier.position, host.frontier.anchor, depth,
                                                true};
                std::vector<std::uint32_t> got_ids(rows, 0xFFFFU), got_pos(rows, 0xFFFFU);
                const bool taken = spec::apply_draft_ring_window(ring, seed.slot, grant, rows,
                    [&](unsigned i, std::uint32_t token, std::uint32_t pos) {
                        got_ids[i] = token;
                        got_pos[i] = pos;
                    });
                // Host-built: the host reads round N, packs anchor + drafts (capped at the grant) and starts at
                // committed + keep; the window is covered only when the pack is at least `rows` long.
                std::vector<unsigned> packed;
                if (host.frontier.ready) {
                    packed.push_back(host.frontier.anchor);
                    unsigned limit = std::min({depth, kStride, strix::exec::kResidentDraftVerifyRows - 1U});
                    for (unsigned i = 0; i < limit; ++i) {
                        const auto& pick = drafts[std::size_t{lane} * kStride + i];
                        if (pick.failure != 0U || pick.token >= kVocab) break;
                        packed.push_back(pick.token);
                    }
                }
                const bool host_covers = host.frontier.ready && keep[seed.window] != 0U && packed.size() >= rows;
                check(taken == host_covers, "consumer covers == host", round, lane);
                if (taken && host_covers) {
                    bool same = true;
                    for (unsigned i = 0; i < rows; ++i)
                        same = same && got_ids[i] == packed[i] && got_pos[i] == committed + keep[seed.window] + i;
                    check(same, "consumer bitwise == host N+1", round, lane);
                    // One position convention before and after N's head commit.
                    const auto take = spec::take_draft_ring_input(entry, grant, rows);
                    const auto start = spec::draft_ring_window_start(entry);
                    check(take.rows == rows && take.start == got_pos[0] && start == got_pos[0],
                          "take / apply / start agree", round, lane);
                    check(spec::draft_ring_start_matches(entry, committed, false) &&
                              spec::draft_ring_start_matches(entry, committed + keep[seed.window], true),
                          "start before head commit == start after", round, lane);
                    check(!spec::draft_ring_start_matches(entry, committed + keep[seed.window], false),
                          "keep counted twice is refused", round, lane);
                    ++consumer_takes;
                } else {
                    ++consumer_fallbacks;
                }
                // A stale lease (evicted + readmitted slot) or a moved frontier always falls back.
                auto stale = grant;
                stale.lease += 1U;
                check(!spec::apply_draft_ring_window(ring, seed.slot, stale, rows,
                                                     [](unsigned, std::uint32_t, std::uint32_t) {}),
                      "consumer stale lease", round, lane);
                auto moved = grant;
                moved.position += 1U;
                check(!spec::apply_draft_ring_window(ring, seed.slot, moved, rows,
                                                     [](unsigned, std::uint32_t, std::uint32_t) {}),
                      "consumer moved frontier", round, lane);
            }
            if (!host.frontier.ready) continue;
            ++ready_lanes;
            check(same_next(entry.next, host), "next bitwise", round, lane);
            // Host packing of anchor + chained drafts (PackRoundTokens over the drafter's picks).
            std::vector<unsigned> packed{host.frontier.anchor};
            unsigned limit = std::min(host.frontier.depth, kStride);
            limit = std::min(limit, strix::exec::kResidentDraftVerifyRows - 1U);
            for (unsigned i = 0; i < limit; ++i) {
                const auto& pick = drafts[std::size_t{lane} * kStride + i];
                if (pick.failure != 0U || pick.token >= kVocab) break;
                packed.push_back(pick.token);
            }
            check(entry.usable == packed.size() && std::equal(packed.begin(), packed.end(), entry.ids), "chained ids",
                  round, lane);
            // A new admission on this slot never takes the stale entry.
            spec::RoundFrontier take = host.frontier;
            take.lease = lease[seed.slot] + 1U;
            check(!spec::matches_round_draft(entry.next.frontier, take, 1U), "stale lease", round, lane);
            ++stale_checks;
            // A corrupted entry fails the reconcile.
            auto corrupt = entry;
            corrupt.next.frontier.position += 1U;
            check(!spec::reconcile_draft_ring(corrupt, expected, keep[seed.window], kVocab), "corrupt", round, lane);
            ++corrupt_checks;
        }
        for (unsigned w = 0; w < windows; ++w) position[slots[w]] += keep[w];
    }
    // Head wrap / skip: a head that moved by more than one round since the last reconcile leaves every slot of both
    // entries not ready, so no consumer takes an unchecked entry; a head that wraps the 32-bit counter still maps
    // round % depth consistently.
    unsigned wrap_checks = 0U;
    for (const std::uint32_t start : {0U, 7U, 0xFFFFFFFEU}) {
        head = start;
        for (auto& entry : storage) {
            entry = {};
            entry.next.frontier = {9U, 4U, 5U, 3U, true};
            entry.keep = 2U;
            entry.bonus = 5U;
            entry.usable = 2U;
            entry.ids[0] = 5U;
            entry.ids[1] = 6U;
        }
        spec::AdvanceDraftRingHead{&head}(0U);
        check(head == start + 1U, "head advance (wrap)", start, 0U);
        const spec::RoundFrontier grant{9U, 4U, 5U, 3U, true};
        check(spec::apply_draft_ring_window(ring, 1U, grant, 2U, [](unsigned, std::uint32_t, std::uint32_t) {}),
              "fresh entry taken", start, 0U);
        check(&ring.at(1U, head - 1U) == &ring.at(1U, start) && &ring.at(1U, head) != &ring.at(1U, head - 1U),
              "wrap slot mapping", start, 0U);
        // Skip: the head moves twice before the host reconciles -> everything leaves the ring.
        spec::AdvanceDraftRingHead{&head}(0U);
        spec::invalidate_draft_ring(ring);
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            check(!ring.at(slot, head).next.frontier.ready && !ring.at(slot, head - 1U).next.frontier.ready,
                  "skip clears both entries", start, slot);
            check(!spec::apply_draft_ring_window(ring, slot, grant, 1U,
                                                 [](unsigned, std::uint32_t, std::uint32_t) {}),
                  "skip falls back", start, slot);
        }
        ++wrap_checks;
    }
    std::uint32_t empty_head = 0U;
    check(spec::newest_draft_ring_entry({storage.data(), &empty_head, kSlots}, 0U) == nullptr, "empty ring", 0U, 0U);
    std::printf("draft-input-ring: ready_lanes=%u stale=%u corrupt=%u ids=%u consumer_takes=%u consumer_fallbacks=%u "
                "wrap=%u failures=%d\n",
                ready_lanes, stale_checks, corrupt_checks, id_checks, consumer_takes, consumer_fallbacks, wrap_checks,
                failures);
    return failures == 0 && ready_lanes > 1000U && consumer_takes > 500U && id_checks > 200U ? EXIT_SUCCESS
                                                                                           : EXIT_FAILURE;
}
