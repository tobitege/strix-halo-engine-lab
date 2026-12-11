#pragma once

// Device ring of the drafter's next inputs (STRIX_SPEC_LAGGED_COMMIT, EXACT, default off).
//
// After a resident round N the device already holds everything round N+1's drafter needs: the greedy prefix (keep)
// of each verify window, the bonus token (the target pick at the last kept row), the accepted tap rows and the next
// frontier (spec::advance_round_draft over the round's seed), and the chained drafts the drafter proposed for N+1.
// The ring copies them per lane slot into one of kDraftRingDepth entries, so a lagged round N+1 can read its inputs
// while round N is still unread on the host. The host finish of round N only reconciles the newest entry against
// the reply it reads (expect_draft_ring_entry); a lane that does not match is dropped from the ring and takes the
// synchronous path.
//
// This header is backend-neutral and host-testable: the writer runs on the device as a pointwise transform and on
// the host in the reference test.

#include "strix/exec/descriptor.hpp"
#include "strix/spec/round_frontier.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DRAFT_RING_HD __host__ __device__
#else
#define STRIX_DRAFT_RING_HD
#endif

namespace strix::spec {

inline constexpr unsigned kDraftRingDepth = 2U;

// One lane's drafter inputs for the next round. ids[0] is the bonus anchor, ids[1..usable) the chained drafts.
struct DraftRingEntry {
    RoundDraftNext next{};
    std::uint32_t keep = 0U;
    std::uint32_t bonus = 0U;
    std::uint32_t usable = 0U;
    std::uint32_t ids[exec::kResidentDraftVerifyRows]{};
};

// Entry of the lane whose window trait is `window` (WindowAdvancePicks: picks per row, window_start / window_keep per
// window lane, draft(drafter lane, i) the i-th chained draft or a token >= vocabulary when there is none). `next` is
// the drafter's advanced frontier for this lane; the entry stays not ready when it disagrees with the window.
template <class Window>
STRIX_DRAFT_RING_HD constexpr DraftRingEntry make_draft_ring_entry(const Window& window, const RoundDraftSeed& seed,
                                                                    unsigned lane, const RoundDraftNext& next,
                                                                    unsigned vocabulary) {
    DraftRingEntry entry{};
    entry.next = next;
    const unsigned start = window.window_start(seed.window);
    const unsigned end = window.window_start(seed.window + 1U);
    const unsigned keep = window.window_keep(seed.window);
    entry.keep = keep;
    entry.bonus = keep != 0U && end > start && keep <= end - start ? static_cast<unsigned>(window(start + keep - 1U))
                                                                   : vocabulary;
    const bool agrees = next.frontier.ready && start == seed.row && end - start == seed.width &&
                        next.frontier.anchor == entry.bonus && next.context.tap_rows == keep;
    if (!agrees) {
        entry.next.frontier.ready = false;
        return entry;
    }
    entry.ids[entry.usable++] = entry.bonus;
    unsigned limit = next.frontier.depth;
    if (limit >= exec::kResidentDraftVerifyRows) limit = exec::kResidentDraftVerifyRows - 1U;
    for (unsigned i = 0U; i < limit; ++i) {
        const unsigned token = window.draft(lane, i);
        if (token >= vocabulary) break;
        entry.ids[entry.usable++] = token;
    }
    return entry;
}

struct DraftRingView {
    DraftRingEntry* entries = nullptr;
    std::uint32_t* head = nullptr;  // rounds written so far; the newest entry is at (head - 1) % kDraftRingDepth
    unsigned slots = 0U;

    [[nodiscard]] STRIX_DRAFT_RING_HD DraftRingEntry& at(unsigned slot, std::uint32_t round) const {
        return entries[std::size_t{round % kDraftRingDepth} * slots + slot];
    }
};

// Pointwise over the drafter lanes of the round: the seed maps a drafter lane to its window and slot. Launched before
// AdvanceDraftRingHead on the same stream, so it writes the entry at the current head (the round being published).
template <class Window>
struct WriteDraftRing {
    const RoundDraftSeed* seeds;
    const RoundDraftNext* next;
    Window window;
    DraftRingView ring;
    unsigned vocabulary;
    unsigned lanes;

    STRIX_DRAFT_RING_HD void operator()(std::size_t lane) const {
        if (lane >= lanes) return;
        const auto& seed = seeds[lane];
        if (seed.width == 0U || seed.slot >= ring.slots) return;
        ring.at(seed.slot, *ring.head) =
            make_draft_ring_entry(window, seed, static_cast<unsigned>(lane), next[lane], vocabulary);
    }
};

// One element after WriteDraftRing on the same stream: publishes the entries just written (newest = head - 1).
struct AdvanceDraftRingHead {
    std::uint32_t* head;
    STRIX_DRAFT_RING_HD void operator()(std::size_t) const { ++*head; }
};

// What the host reads from round N's reply for one drafter lane (top/keep/usable per window, the window's stop
// ids): the same successor the drafter's host path computes (observe of the reply, then the finish reset of a lane
// whose window was not fully usable).
[[nodiscard]] constexpr RoundDraftNext expect_draft_ring_next(const RoundDraftSeed& seed, std::span<const unsigned> top,
                                                              std::span<const unsigned> keep,
                                                              std::span<const unsigned> usable,
                                                              std::span<const unsigned> stops, unsigned vocabulary) {
    if (seed.width == 0U) return {{}, {}, seed.slot};
    const unsigned accepted = usable[seed.window] == seed.width ? keep[seed.window] : 0U;
    const unsigned id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : vocabulary;
    bool stopped = false;
    for (const auto stop : stops) stopped = stopped || stop == id;
    auto next = advance_round_draft(seed, accepted, id, stopped, vocabulary);
    if (usable[seed.window] != seed.width) next.frontier.ready = false;
    return next;
}

[[nodiscard]] constexpr bool same_round_draft_next(const RoundDraftNext& a, const RoundDraftNext& b) noexcept {
    return a.context.taps == b.context.taps && a.context.tap_begin == b.context.tap_begin &&
           a.context.tap_rows == b.context.tap_rows && a.context.frontier == b.context.frontier &&
           a.context.anchor == b.context.anchor && a.context.clear_failure == b.context.clear_failure &&
           a.frontier == b.frontier && a.slot == b.slot;
}

// Host packing of a ready successor's next window (anchor + chained drafts), the same rule as make_draft_ring_entry
// and the round packing: at most min(depth, verify rows - 1) drafts, the chain ends at the first token >= vocabulary.
// `draft(i)` is the i-th chained draft. Returns the count written to ids.
template <class Draft>
[[nodiscard]] constexpr unsigned expect_draft_ring_ids(const RoundDraftNext& expected, const Draft& draft,
                                                       unsigned vocabulary,
                                                       std::uint32_t (&ids)[exec::kResidentDraftVerifyRows]) {
    if (!expected.frontier.ready) return 0U;
    unsigned usable = 0U;
    ids[usable++] = expected.frontier.anchor;
    unsigned limit = expected.frontier.depth;
    if (limit >= exec::kResidentDraftVerifyRows) limit = exec::kResidentDraftVerifyRows - 1U;
    for (unsigned i = 0U; i < limit; ++i) {
        const unsigned token = draft(i);
        if (token >= vocabulary) break;
        ids[usable++] = token;
    }
    return usable;
}

// Host check of the newest ring entry against the reply read for the lane. A ready entry must equal the host's
// successor bitwise, carry the bonus as its anchor and hold a well formed chain: 1 <= usable <= 1 + min(depth,
// verify rows - 1) and every chained draft below the vocabulary. When the host also holds the chained drafts
// (`expected_ids`, from expect_draft_ring_ids) the chain must match them bitwise, usable included. A not-ready entry
// is always safe (the lane reads synchronously).
[[nodiscard]] constexpr bool reconcile_draft_ring(const DraftRingEntry& entry, const RoundDraftNext& expected,
                                                  unsigned keep, unsigned vocabulary,
                                                  std::span<const std::uint32_t> expected_ids = {}) noexcept {
    if (!entry.next.frontier.ready) return true;
    if (!expected.frontier.ready || !same_round_draft_next(entry.next, expected) || entry.keep != keep ||
        entry.usable == 0U || entry.ids[0] != expected.frontier.anchor || entry.bonus != entry.ids[0])
        return false;
    unsigned limit = expected.frontier.depth;
    if (limit >= exec::kResidentDraftVerifyRows) limit = exec::kResidentDraftVerifyRows - 1U;
    if (entry.usable > limit + 1U) return false;
    for (unsigned i = 1U; i < entry.usable; ++i)
        if (entry.ids[i] >= vocabulary) return false;
    if (expected_ids.empty()) return true;
    if (expected_ids.size() != entry.usable) return false;
    for (unsigned i = 0U; i < entry.usable; ++i)
        if (entry.ids[i] != expected_ids[i]) return false;
    return true;
}

// A head that moved by more than one round since the last reconcile (a skipped finish, a wrap) leaves entries the
// host never checked: every slot of every entry leaves the ring.
inline void invalidate_draft_ring(const DraftRingView& ring) noexcept {
    for (std::uint32_t round = 0U; round < kDraftRingDepth; ++round)
        for (unsigned slot = 0U; slot < ring.slots; ++slot) ring.at(slot, round).next.frontier.ready = false;
}

// --- Consumer: round N+1's inputs from the ring (lagged round) ---
//
// The lagged round N+1 is prepared before the host reads round N. Its window for a lane is the ring's newest entry:
// the first row is the bonus (ids[0]) and the next rows the chained drafts, at positions draft_ring_window_start(entry)
// + i. The start is the entry's own frontier (advance_round_draft: the drafter frontier of round N moved by keep_N,
// which is the lane's committed rows before N's head commits + keep_N): it does not depend on whether the host has
// committed N's head yet. The entry is taken only when it is ready and its lease (sequence, frontier position, anchor)
// matches the take the scheduler grants (matches_round_draft); otherwise the lane falls back to the synchronous path.
struct DraftRingInput {
    std::uint32_t start = 0U;  // position of ids[0]
    std::uint32_t rows = 0U;   // rows of the window, 0 = fall back to the synchronous path
    std::uint32_t ids[exec::kResidentDraftVerifyRows]{};
};

// The one definition of round N+1's first position for a ring entry (every consumer uses it).
[[nodiscard]] STRIX_DRAFT_RING_HD constexpr std::uint32_t draft_ring_window_start(const DraftRingEntry& entry) noexcept {
    return entry.next.frontier.position;
}

// Host check of the start against the lane's committed rows: before N's head commits the start is committed + keep_N,
// after it the start is committed (the commit moved the lane by keep_N).
[[nodiscard]] constexpr bool draft_ring_start_matches(const DraftRingEntry& entry, std::uint32_t committed,
                                                      bool head_committed) noexcept {
    const std::uint64_t at = std::uint64_t{committed} + (head_committed ? 0U : entry.keep);
    return std::uint64_t{draft_ring_window_start(entry)} == at;
}

// The entry may be taken: ready chain, a kept head, a lease that matches, room for the window's positions.
[[nodiscard]] STRIX_DRAFT_RING_HD constexpr bool draft_ring_entry_takes(const DraftRingEntry& entry,
                                                                      const RoundFrontier& expected) noexcept {
    return entry.usable != 0U && entry.usable <= exec::kResidentDraftVerifyRows && entry.keep != 0U &&
           matches_round_draft(entry.next.frontier, expected, 1U) &&
           draft_ring_window_start(entry) <= UINT32_MAX - exec::kResidentDraftVerifyRows;
}

// `expected`: the grant for the lane (lease = sequence, position / anchor of the frontier the drafter must stand at,
// depth = drafts granted). `rows` caps the window (0 = the whole chain). A take needs ready + matching lease.
[[nodiscard]] STRIX_DRAFT_RING_HD constexpr DraftRingInput take_draft_ring_input(const DraftRingEntry& entry,
                                                                                const RoundFrontier& expected,
                                                                                unsigned rows) noexcept {
    DraftRingInput input{};
    if (!draft_ring_entry_takes(entry, expected)) return input;
    unsigned take = entry.usable;
    if (expected.depth + 1U < take) take = expected.depth + 1U;
    if (rows != 0U && rows < take) take = rows;
    input.start = draft_ring_window_start(entry);
    input.rows = take;
    for (unsigned i = 0U; i < take; ++i) input.ids[i] = entry.ids[i];
    return input;
}

// The newest entry of `slot` (head - 1), or nullptr when the ring holds no round yet.
[[nodiscard]] STRIX_DRAFT_RING_HD inline const DraftRingEntry* newest_draft_ring_entry(const DraftRingView& ring,
                                                                                      unsigned slot) noexcept {
    if (ring.entries == nullptr || ring.head == nullptr || *ring.head == 0U || slot >= ring.slots) return nullptr;
    return &ring.at(slot, *ring.head - 1U);
}

// Host / device form of the lagged round's window rows for one lane: `window_rows` rows of the planned window are
// taken from the ring only when the whole window is covered (take.rows >= window_rows); a partial cover falls back.
// Writes token / position of each row through `row(i, token, position)`; returns false for the synchronous path.
template <class Row>
STRIX_DRAFT_RING_HD constexpr bool apply_draft_ring_window(const DraftRingView& ring, unsigned slot,
                                                         const RoundFrontier& expected, unsigned window_rows,
                                                         const Row& row) {
    const auto* entry = newest_draft_ring_entry(ring, slot);
    if (entry == nullptr || window_rows == 0U) return false;
    // Same rule as take_draft_ring_input, reading the entry in place (no per-thread copy of the id array).
    if (!draft_ring_entry_takes(*entry, expected)) return false;
    unsigned take = entry->usable;
    if (expected.depth + 1U < take) take = expected.depth + 1U;
    if (take < window_rows) return false;
    const std::uint32_t start = draft_ring_window_start(*entry);
    for (unsigned i = 0U; i < window_rows; ++i) row(i, entry->ids[i], start + i);
    return true;
}

// --- Device-planned round N+1 (no host read of round N) ---
//
// The host plans round N+1 before it reads round N. Per lane it knows the lease (the target's tap sequence of the
// slot), the planned window start (the head's full-acceptance frontier: committed rows + staged head rows) and the
// drafts it grants, but not N's bonus. The expected frontier then takes the entry's own anchor (make_draft_ring_entry
// publishes an entry only when its anchor is the bonus at the last kept row) and the shared start rule:
// draft_ring_window_start(entry) = committed + device keep_N must equal the planned start, so a partial keep of N
// falls back exactly as on the host path.
struct DraftRingGrant {
    std::uint64_t lease = 0U;
    std::uint32_t start = 0U;  // planned position of the window's first row
    std::uint32_t depth = 0U;  // drafts granted (>= 1)
};

// The grant of a planned window of `rows` rows (a one-row window still grants one draft: matches_round_draft needs
// a nonzero depth; the window rule caps the take at `rows`).
[[nodiscard]] constexpr DraftRingGrant make_draft_ring_grant(std::uint64_t lease, std::uint32_t start,
                                                             unsigned rows) noexcept {
    return {lease, start, rows > 1U ? rows - 1U : 1U};
}

[[nodiscard]] STRIX_DRAFT_RING_HD constexpr RoundFrontier draft_ring_grant_frontier(const DraftRingEntry& entry,
                                                                                   const DraftRingGrant& grant) noexcept {
    return {grant.lease, grant.start, entry.next.frontier.anchor, grant.depth, true};
}

// One lane of serve::ApplyDraftRingRows (the device body and its host reference): rows [starts[lane],
// starts[lane + 1]) of `table` (`capacity` rows; Row has token / position) take the newest entry of slots[lane] under
// grants[lane]. False: the rows are left as planned and the lane falls back.
template <class Row>
STRIX_DRAFT_RING_HD constexpr bool apply_draft_ring_lane(Row* table, const std::uint32_t* starts,
                                                         const std::uint32_t* slots, const DraftRingGrant* grants,
                                                         const DraftRingView& ring, unsigned lane,
                                                         unsigned capacity) {
    const auto start = starts[lane];
    const auto end = starts[lane + 1U];
    if (start > end || end > capacity) return false;
    const auto* entry = newest_draft_ring_entry(ring, slots[lane]);
    if (entry == nullptr) return false;
    Row* window = table + start;
    return apply_draft_ring_window(ring, slots[lane], draft_ring_grant_frontier(*entry, grants[lane]), end - start,
        [window](unsigned i, std::uint32_t token, std::uint32_t position) {
            window[i].token = token;
            window[i].position = position;
        });
}

}  // namespace strix::spec
