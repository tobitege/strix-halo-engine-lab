// Host unit and oracle tests of the paged-history trigram lookup (strix/spec/lookup/device_paged_lookup.hpp): the
// query against an exhaustive scan (longest suffix >= 6, newest source on a tie) whenever no index set has evicted,
// against an independent model of the 4-way sets always, soundness of every proposal, the copy bounds by cohort width,
// the overlapping copy on periodic text, arbitrary and corrupted index images, lane retirement, the multi-slot token
// arena, the index sizing by slot capacity, and histories of 1 Mi tokens (a source ~1 Mi tokens back, and measured
// retention of a high-entropy history at each index size). Prints one PASS line; exit 0 only on PASS.
#include "strix/spec/lookup/device_paged_lookup.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <deque>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace strix::lookup;
using paged::Proposal;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template <class F> bool throws_invalid(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

struct Best {
    std::uint32_t length = 0, end = 0;
};

// q[i] of the oracle: plain vector + pending.
std::uint32_t query_token(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::size_t i) {
    return i == h.size() ? pending : h[i];
}
std::uint32_t oracle_length(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::size_t end) {
    std::uint32_t length = 0;
    while (length < 64U && length <= end && h[end - length] == query_token(h, pending, h.size() - length)) ++length;
    return length;
}
// Exhaustive scan of every source end: longest suffix (>= 6, counted to 64), newest on a tie.
Best exhaustive(const std::vector<std::uint32_t>& h, std::uint32_t pending) {
    Best best;
    for (std::size_t end = 0; end + 2U <= h.size(); ++end) {
        const auto length = oracle_length(h, pending, end);
        if (length >= 6U && length >= best.length) best = {length, static_cast<std::uint32_t>(end)};
    }
    return best;
}

// Independent model of the index: per set, the positions of its 4 newest insertions (newest first) with their hash.
struct SetModel {
    struct Entry {
        std::uint32_t hash, position;
    };
    std::unordered_map<std::uint32_t, std::deque<Entry>> sets;
    std::uint32_t set_mask = 0x3ffU;  // sets - 1 of the slot under test
    bool evicted = false;

    void append(const std::vector<std::uint32_t>& h) {  // h.back() was just committed
        const auto p = h.size() - 1U;
        if (p % 4U != 3U) return;
        const auto hash = paged::trigram_hash(h[p - 2U], h[p - 1U], h[p]);
        auto& set = sets[hash & set_mask];
        set.push_front({hash, static_cast<std::uint32_t>(p)});
        if (set.size() > 4U) {
            set.pop_back();
            evicted = true;
        }
    }
    Best query(const std::vector<std::uint32_t>& h, std::uint32_t pending) const {
        Best best;
        for (std::size_t j = 0; j < 4U && h.size() >= j + 2U; ++j) {
            const auto last = h.size() - j;
            const auto hash = paged::trigram_hash(query_token(h, pending, last - 2U), query_token(h, pending, last - 1U),
                query_token(h, pending, last));
            const auto found = sets.find(hash & set_mask);
            if (found == sets.end()) continue;
            for (const auto& entry : found->second) {
                if ((entry.hash >> 21U) != (hash >> 21U)) continue;
                const std::size_t end = entry.position + j;
                if (end + 2U > h.size()) continue;
                const auto length = oracle_length(h, pending, end);
                if (length < 6U) continue;
                if (length > best.length || (length == best.length && end > best.end))
                    best = {length, static_cast<std::uint32_t>(end)};
            }
        }
        return best;
    }
};

// The proposal is a real match of the reported length and copies the continuation of the source in
// x = history + pending + proposal (the committed continuation, then the overlap).
void check_sound(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::uint32_t room, const Proposal& p) {
    if (p.match_length == 0U) {
        require(p.count == 0U, "no match proposes nothing");
        return;
    }
    require(p.match_length >= 6U && p.source_end + 2U <= h.size(), "match bounds");
    require(oracle_length(h, pending, p.source_end) == p.match_length, "reported length is the real suffix length");
    require(p.count == std::min<std::uint32_t>(room, 15U), "copy length is min(room, 15)");
    std::vector<std::uint32_t> x = h;
    x.push_back(pending);
    for (std::uint32_t k = 0; k < p.count; ++k) {
        require(p.tokens[k] == x[p.source_end + 1U + k], "copied tokens are the source continuation");
        x.push_back(p.tokens[k]);
    }
}
void check_equals(const Proposal& p, const Best& expected, const char* what) {
    require(p.match_length == expected.length && (expected.length == 0U || p.source_end == expected.end), what);
}

struct Stream {
    paged::TokenArena arena;
    paged::Slot slot;
    std::vector<std::uint32_t> h;
    SetModel model;

    explicit Stream(std::uint32_t pages = 8U) : arena(pages), slot(arena, pages << paged::kHistoryPageShift) {
        model.set_mask = (1U << slot.sets_log2()) - 1U;
    }
    void append(std::uint32_t token) {
        require(slot.append(token), "stream append");
        h.push_back(token);
        model.append(h);
    }
    void append(const std::vector<std::uint32_t>& tokens) {
        for (const auto t : tokens) append(t);
    }
};

void check_constants() {
    require(paged::kWays == 4U && paged::kMinSetsLog2 == 10U && paged::kMaxSetsLog2 == 18U, "4 ways, 2^10 .. 2^18 sets");
    require(paged::kMaxHistory == 1048576U && paged::kHistoryMaxPages == 1024U, "1 Mi tokens in 1,024 pages");
    require(paged::kMinSuffix == 6U && paged::kMaxCopy == 15U, "suffix and copy bounds");
    require(paged::copy_cap(1U) == 15U && paged::copy_cap(4U) == 15U && paged::copy_cap(5U) == 7U &&
            paged::copy_cap(8U) == 7U, "copy cap by cohort width");
    require(parse_paged_lookup_mode("") == PagedLookupMode::off && parse_paged_lookup_mode("on") == PagedLookupMode::on &&
            paged_lookup_default == PagedLookupMode::off, "mode");
}

// The index is sized from the slot's token capacity: a power of two of sets, 4 bytes of index per token at a
// power-of-two capacity and up to just under 8 in between, 16 KiB at the least and 4 MiB at the most.
void check_index_sizing() {
    constexpr std::uint32_t KiB = 1024U;
    struct Case {
        std::uint32_t capacity, sets_log2, bytes;
    };
    const Case cases[] = {
        {1U, 10U, 16U * KiB}, {1000U, 10U, 16U * KiB}, {4096U, 10U, 16U * KiB}, {4097U, 11U, 32U * KiB},
        {8192U, 11U, 32U * KiB}, {65536U, 14U, 256U * KiB}, {65537U, 15U, 512U * KiB}, {131072U, 15U, 512U * KiB},
        {262144U, 16U, 1024U * KiB}, {524288U, 17U, 2048U * KiB}, {1048576U, 18U, 4096U * KiB},
    };
    paged::TokenArena arena(1U);
    for (const auto& c : cases) {
        require(paged::sets_log2_for(c.capacity) == c.sets_log2 && paged::index_bytes(c.sets_log2) == c.bytes &&
                paged::index_entries(c.sets_log2) == c.bytes / 4U, "index size of a slot capacity");
        const paged::Slot slot(arena, c.capacity);
        require(slot.sets_log2() == c.sets_log2 && slot.index().size_bytes() == c.bytes && slot.capacity() == c.capacity,
            "a slot's index image has the size of its capacity");
        if (c.capacity >= 4096U)
            require(c.bytes == 4U * std::bit_ceil(c.capacity) && c.bytes >= 4U * std::uint64_t{c.capacity} &&
                    c.bytes < 8U * std::uint64_t{c.capacity}, "4 to just under 8 bytes of index per token of capacity");
    }
    require(paged::sets_log2_for(std::uint64_t{1U} << 40U) == 18U, "the set count is bounded at 2^18");
    require(paged::valid_sets_log2(10U) && paged::valid_sets_log2(18U) && !paged::valid_sets_log2(9U) && !paged::valid_sets_log2(19U),
        "valid set counts");
    // Set bits and tag bits of the hash are disjoint at every size; an entry's position field holds every position.
    for (std::uint32_t log2 = 10U; log2 <= 18U; ++log2)
        require(paged::set_of(0xffffffffU, log2) == (1U << log2) - 1U && (paged::set_of(0xffffffffU, log2) >> 21U) == 0U &&
                paged::set_of(0xffe00000U, log2) == 0U, "set bits are below the tag bits");
    require(paged::tag_of(0xffe00000U) == 0x7ffU && (paged::entry_of(0U, paged::kMaxHistory - 1U) & paged::kPositionMask) == paged::kMaxHistory,
        "tag and position fields");
    require(throws_invalid([&] { paged::Slot bad(arena, 0U); }) && throws_invalid([&] { paged::Slot bad(arena, paged::kMaxHistory + 1U); }),
        "slot capacity is 1 .. 1 Mi");
    // The capacity bounds the slot.
    paged::TokenArena two(2U);
    paged::Slot small(two, 1500U);
    for (std::uint32_t i = 0; i < 1500U; ++i) require(small.append(i), "append to capacity");
    require(!small.append(1U) && small.size() == 1500U && small.page_table().size() == 2U, "a full slot refuses a token");
}

// Random streams with planted repeats. The query equals the set model always and the exhaustive scan whenever no set
// has evicted an entry.
void check_random_streams() {
    std::mt19937 random(3U);
    std::uint64_t queries = 0, hits = 0, exhaustive_checked = 0, exhaustive_hits = 0, evicted_streams = 0;
    for (std::uint32_t trial = 0; trial < 240U; ++trial) {
        Stream s;
        const std::uint32_t alphabet = trial % 3U == 0U ? 2U + trial % 5U : 40U + static_cast<std::uint32_t>(random() % 5000U);
        const std::uint32_t length = 20U + static_cast<std::uint32_t>(random() % 2500U);
        const auto probe = [&](std::uint32_t pending) {
            const std::uint32_t room = static_cast<std::uint32_t>(random() % 18U);
            const auto proposal = s.slot.propose(pending, room);
            check_sound(s.h, pending, room, proposal);
            check_equals(proposal, s.model.query(s.h, pending), "query equals the 4-way set model");
            ++queries;
            hits += proposal.match_length != 0U;
            if (!s.model.evicted) {
                const auto all = exhaustive(s.h, pending);
                check_equals(proposal, all, "without evictions the query equals the exhaustive longest / newest scan");
                ++exhaustive_checked;
                exhaustive_hits += all.length != 0U;
            }
        };
        while (s.h.size() < length) {
            if (s.h.size() > 40U && random() % 12U == 0U) {  // replay an earlier span, then ask for its next token
                const std::size_t from = random() % (s.h.size() - 8U), span = 3U + random() % 40U;
                std::size_t i = 0;
                for (; i < span && from + i + 1U < s.h.size(); ++i) s.append(s.h[from + i]);
                probe(s.h[from + i]);
            } else {
                s.append(static_cast<std::uint32_t>(random() % alphabet));
            }
            if (s.h.size() % 7U == 0U)
                probe(random() % 2U == 0U ? s.h[random() % s.h.size()] : static_cast<std::uint32_t>(random() % alphabet));
        }
        evicted_streams += s.model.evicted;
    }
    std::cout << "random streams: " << queries << " queries, " << hits << " hits, " << exhaustive_checked
              << " checked against the exhaustive scan (" << exhaustive_hits << " hits), " << evicted_streams
              << " streams with evictions\n";
    require(hits > 2000U && exhaustive_hits > 500U && evicted_streams > 20U, "random streams cover hits and evictions");
}

std::vector<std::uint32_t> unique_tokens(std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint32_t> out(count);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = first + i;
    return out;
}

void check_semantics() {
    // Tokens 1000.. are unique filler; X is a repeated 8-token span; A and B are different continuations.
    const auto X = unique_tokens(100U, 8U), A = unique_tokens(200U, 20U), B = unique_tokens(300U, 20U);
    const auto X5 = std::vector<std::uint32_t>(X.begin() + 3, X.end());  // last 5 of X
    const auto X6 = std::vector<std::uint32_t>(X.begin() + 2, X.end());  // last 6 of X
    const auto without_last = [](std::vector<std::uint32_t> v) {
        v.pop_back();
        return v;
    };
    for (std::uint32_t shift = 0; shift < 4U; ++shift) {  // every alignment of the sources against the index stride
        std::uint32_t filler = 1000U;
        const auto fill = [&](Stream& s, std::uint32_t count) {
            for (std::uint32_t i = 0; i < count; ++i) s.append(filler++);
        };
        {   // Tie on length: the newest source wins and its continuation is copied whole (no agreement with the older).
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(A);
            fill(s, 41U);
            s.append(X);
            s.append(B);
            fill(s, 50U);
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 8U && p.count == 15U && p.tokens[0] == B[0] && p.tokens[14] == B[14],
                "equal suffixes: the newest source is copied");
            check_equals(p, exhaustive(s.h, X.back()), "tie equals the exhaustive scan");
            // Cohort width bounds the copy: 15 up to 4 lanes, 7 at 8 lanes; a lane's own room bounds it further.
            for (const std::uint32_t lanes : {1U, 4U, 8U}) {
                std::vector<const paged::Slot*> slots(lanes, &s.slot);
                std::vector<std::uint32_t> pending(lanes, X.back()), room(lanes, 15U);
                room[0] = 3U;
                std::vector<Proposal> proposals(lanes);
                const auto retired = paged::propose_lanes(slots, pending, room, proposals);
                require(proposals[0].count == 3U, "a lane's room bounds its copy");
                for (std::uint32_t lane = 1; lane < lanes; ++lane)
                    require(proposals[lane].count == (lanes <= 4U ? 15U : 7U), "copy cap of the cohort width");
                require(retired.neural_count == 0U && retired.matched == (lanes == 64U ? ~0ULL : (1ULL << lanes) - 1U),
                    "every matched lane retires");
            }
        }
        {   // A longer suffix at an older source beats a shorter one at a newer source.
            Stream s;
            const auto lead = unique_tokens(500U, 4U);
            fill(s, 30U + shift);
            s.append(lead);
            s.append(X);
            s.append(A);
            fill(s, 37U);
            s.append(X);
            s.append(B);
            fill(s, 50U);
            s.append(lead);
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 12U && p.tokens[0] == A[0] && p.count == 15U, "the longest suffix wins over the newest");
            check_equals(p, exhaustive(s.h, X.back()), "longest equals the exhaustive scan");
        }
        {   // Minimum suffix: 5 matching tokens propose nothing, 6 propose.
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(A);
            fill(s, 50U);
            s.append(without_last(X5));
            require(s.slot.propose(X.back(), 15U).match_length == 0U && exhaustive(s.h, X.back()).length == 0U,
                "a 5-token suffix is below the minimum");
            Stream t;
            filler = 1000U;
            fill(t, 30U + shift);
            t.append(X);
            t.append(A);
            fill(t, 50U);
            t.append(without_last(X6));
            const auto p = t.slot.propose(X.back(), 15U);
            require(p.match_length == 6U && p.tokens[0] == A[0], "a 6-token suffix proposes");
            // The pending token is part of the suffix: another pending token has no match.
            require(t.slot.propose(X.back() + 1U, 15U).match_length == 0U, "the pending token is matched");
            require(t.slot.propose(X.back(), 0U).count == 0U, "no room, no copy");
        }
        {   // A source near the end: the copy takes the 10 committed tokens after it, then the pending token, then its
            // own first tokens (the stream the match predicts repeats with period 11).
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(unique_tokens(600U, 3U));
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 8U && p.count == 15U && p.tokens[0] == 600U && p.tokens[3] == X[0] && p.tokens[9] == X[6],
                "the committed continuation is copied first");
            require(p.tokens[10] == X.back() && p.tokens[11] == 600U && p.tokens[13] == 602U && p.tokens[14] == X[0],
                "past the committed end the copy continues the period: pending, then its own output");
            const auto bounded = s.slot.propose(X.back(), 4U);
            require(bounded.count == 4U && bounded.tokens[3] == X[0], "room bounds the copy");
        }
    }
    // Short histories never read out of range.
    for (std::uint32_t n = 0; n < 12U; ++n) {
        Stream s;
        for (std::uint32_t i = 0; i < n; ++i) s.append(7U);
        const auto p = s.slot.propose(7U, 15U);
        check_sound(s.h, 7U, 15U, p);
        check_equals(p, exhaustive(s.h, 7U), "constant short history");
    }
}

void check_retirement() {
    Proposal proposals[5];
    proposals[0].count = 15U;
    proposals[2].count = 1U;
    proposals[3].count = 4U;
    const auto all = paged::retire_matched_lanes(proposals, 5U);
    require(all.matched == 0b01101U && all.neural_count == 2U && all.neural[0] == 1U && all.neural[1] == 4U,
        "matched lanes leave the neural batch");
    const auto strict = paged::retire_matched_lanes(proposals, 5U, 4U);
    require(strict.matched == 0b01001U && strict.neural_count == 3U && strict.neural[1] == 2U, "minimum copy to retire");
    const auto solo = paged::retire_matched_lanes(proposals + 1, 1U);
    require(solo.matched == 0U && solo.neural_count == 1U && solo.neural[0] == 0U, "a single stream without a match drafts neurally");
    require(paged::retire_matched_lanes(proposals, 1U).matched == 1U, "a single stream with a match retires");
    require(all.valid() && strict.valid() && solo.valid(), "retirements of up to 64 lanes are valid");
    // 64 lanes are served; more are refused whole (no lane is silently dropped from both sets).
    std::vector<Proposal> wide(65U);
    for (std::uint32_t lane = 0; lane < 65U; ++lane) wide[lane].count = lane % 2U;
    const auto full = paged::retire_matched_lanes(wide.data(), 64U);
    require(full.valid() && full.matched == 0xaaaaaaaaaaaaaaaaULL && full.neural_count == 32U && full.neural[31] == 62U,
        "64 lanes: each lane is matched or neural");
    const auto refused = paged::retire_matched_lanes(wide.data(), 65U);
    require(!refused.valid() && refused.neural_count == paged::kLaneCountRefused && refused.matched == 0U,
        "more than 64 lanes are refused, not truncated");
    std::vector<const paged::Slot*> slots(65U, nullptr);
    std::vector<std::uint32_t> pending(65U), room(65U);
    require(throws_invalid([&] { (void)paged::propose_lanes(slots, pending, room, wide); }), "the host round refuses more than 64 lanes");
}

// Periodic text (token runs, tables, repeated lines). Every source of a periodic suffix ties at the suffix cap and the
// newest wins, with only period - 1 committed tokens after it: the copy continues the period through the pending token
// and its own output, so every period yields the full copy and the lane retires with a full proposal.
void check_periodic() {
    for (const std::uint32_t period : {1U, 2U, 3U, 5U, 8U, 12U, 20U, 37U, 100U})
        for (const std::uint32_t lanes : {1U, 4U, 8U})
            for (std::uint32_t phase = 0; phase < std::min(period, 9U); ++phase) {
                Stream s;
                const std::uint32_t length = 400U + phase;
                const auto token = [&](std::uint32_t i) { return 7000U + i % period; };
                for (std::uint32_t i = 0; i < length; ++i) s.append(token(i));
                const std::uint32_t pending = token(length), cap = paged::copy_cap(lanes);
                std::vector<const paged::Slot*> slots(lanes, &s.slot);
                std::vector<std::uint32_t> pendings(lanes, pending), room(lanes, cap);
                std::vector<Proposal> proposals(lanes);
                const auto retired = paged::propose_lanes(slots, pendings, room, proposals);
                require(retired.valid() && retired.neural_count == 0U, "periodic lanes retire from the neural drafter");
                for (const auto& p : proposals) {
                    check_sound(s.h, pending, cap, p);
                    require(p.count == cap, "periodic text yields the full copy at every period");
                    for (std::uint32_t k = 0; k < p.count; ++k)
                        require(p.tokens[k] == token(length + 1U + k), "the copy is the periodic continuation");
                    // The newest admissible source: one period back (two tokens back for a run of one token, since a
                    // source needs one committed token after it).
                    if (period <= 64U)
                        require(p.source_end == length - std::max(period, 2U), "the newest source of the period is chosen");
                }
                // A lane that retires at min_copy carries a full proposal, also when min_copy is the cap itself.
                require(paged::retire_matched_lanes(proposals.data(), lanes, cap).neural_count == 0U, "full proposals pass any min_copy");
            }
    // A period that starts late: 3 committed tokens after the newest source, 15 copied.
    Stream s;
    for (std::uint32_t i = 0; i < 50U; ++i) s.append(100U + i);
    for (std::uint32_t i = 0; i < 31U; ++i) s.append(9000U + i % 4U);
    const auto p = s.slot.propose(9000U + 31U % 4U, 15U);
    check_sound(s.h, 9000U + 31U % 4U, 15U, p);
    require(p.count == 15U && p.source_end == s.h.size() - 4U && p.tokens[0] == 9000U && p.tokens[14] == 9002U, "late period");
}

// Any index content is safe: every proposal from an arbitrary index image is a real match or none. Covers random
// words, entries whose tag matches the query with position field 0 (the form insert() never writes), positions past the
// committed end, and positions at both ends of the field.
void check_arbitrary_index() {
    std::mt19937 random(77U);
    std::uint64_t proposals = 0, matches = 0;
    for (std::uint32_t trial = 0; trial < 60U; ++trial) {
        Stream s(4U);
        const std::uint32_t log2 = s.slot.sets_log2(), length = 3U + static_cast<std::uint32_t>(random() % 3000U);
        for (std::uint32_t i = 0; i < length; ++i) s.append(static_cast<std::uint32_t>(random() % (trial % 2U ? 2U : 3000U)));
        const auto view = s.slot.view();
        std::vector<std::uint32_t> image(s.slot.index().begin(), s.slot.index().end());
        const auto ask = [&](std::uint32_t pending) {
            Proposal p;
            paged::propose(image.data(), log2, view, pending, 15U, p);
            check_sound(s.h, pending, 15U, p);
            ++proposals;
            matches += p.match_length != 0U;
            return p;
        };
        const std::uint32_t pending = s.h[random() % s.h.size()];
        // The four query trigrams and their tags.
        std::vector<std::uint32_t> hashes;
        for (std::uint32_t j = 0; j < 4U && s.h.size() >= j + 2U; ++j) {
            const auto last = s.h.size() - j;
            hashes.push_back(paged::trigram_hash(query_token(s.h, pending, last - 2U), query_token(s.h, pending, last - 1U),
                query_token(s.h, pending, last)));
        }
        const auto plant = [&](std::uint32_t position_field) {
            for (const auto hash : hashes)
                for (std::uint32_t way = 0; way < 4U; ++way)
                    image[std::size_t{paged::set_of(hash, log2)} * 4U + way] = (paged::tag_of(hash) << 21U) | position_field;
        };
        // 1. Position field 0 under a matching tag in every way of every probed set: no source, no read.
        plant(0U);
        require(ask(pending).match_length == 0U, "an entry with position field 0 is not a source");
        // 2. Fields at the ends of the range and around the committed end.
        for (const std::uint32_t field : {1U, 2U, 3U, length - 1U, length, length + 1U, length + 2U, length + 5U, 0x100000U,
                 0x100001U, 0x1ffffdU, 0x1ffffeU, 0x1fffffU}) {
            plant(field);
            static_cast<void>(ask(pending));
        }
        // 3. Every in-range field under a matching tag: each candidate is verified against the history.
        for (std::uint32_t field = 1U; field <= length + 4U; field += 1U + length / 97U) {
            plant(field);
            static_cast<void>(ask(pending));
        }
        // 4. Random words everywhere (an image that was never cleared).
        for (auto& word : image) word = static_cast<std::uint32_t>(random());
        for (std::uint32_t q = 0; q < 8U; ++q) static_cast<void>(ask(s.h[random() % s.h.size()]));
        // 5. Random low position fields with the tag of the real entry kept (plausible stale entries).
        image.assign(s.slot.index().begin(), s.slot.index().end());
        for (auto& word : image)
            if (word != 0U && random() % 2U == 0U) word = (word & ~paged::kPositionMask) | (static_cast<std::uint32_t>(random()) % (length + 8U));
        for (std::uint32_t q = 0; q < 8U; ++q) static_cast<void>(ask(s.h[random() % s.h.size()]));
    }
    std::cout << "arbitrary index images: " << proposals << " queries, " << matches << " verified matches\n";
    require(matches > 100U, "arbitrary images still produce verified matches");
}

// The shared commit statement of the device append: it equals the host slot and stops at the first unmapped page.
void check_append_committed() {
    paged::TokenArena arena(4U);
    paged::Slot slot(arena, 4096U);
    std::mt19937 random(5U);
    std::vector<std::uint32_t> fresh(3000U);
    for (auto& token : fresh) token = static_cast<std::uint32_t>(random() % 50U);
    for (const auto token : fresh) require(slot.append(token), "host append");
    // A device-side image: its own arena, a table with stale entries past the mapped pages (they name page 0).
    std::vector<std::uint32_t> tokens(4U * 1024U, 0xdeadbeefU), index(paged::index_entries(slot.sets_log2()), 0U);
    const std::uint32_t table[4] = {2U, 1U, 0U, 0U};
    std::uint32_t size = 0;
    for (std::uint32_t done = 0; done < 3000U; done += 250U)
        size = paged::append_committed(tokens.data(), table, 3U, index.data(), slot.sets_log2(), size, fresh.data() + done, 250U);
    require(size == 3000U && std::ranges::equal(index, slot.index()), "the commit statement builds the host slot's index image");
    for (std::uint32_t p = 0; p < 3000U; ++p)
        require(tokens[(std::size_t{table[p >> 10U]} << 10U) + (p & 1023U)] == fresh[p], "the commit statement writes the paged history");
    // 72 tokens fit the last mapped page; the rest would go through the stale table entry into page 0.
    const auto before = tokens;
    const auto index_before = index;
    size = paged::append_committed(tokens.data(), table, 3U, index.data(), slot.sets_log2(), size, fresh.data(), 500U);
    require(size == 3072U, "the commit stops at the first unmapped position");
    // Positions 3000 .. 3071 are the last 72 entries of arena page 0 (table[2]); position 3072 would be entry 0 of the
    // page the stale table[3] names, which is page 0 again: the first tokens of this slot's own third page.
    require(std::equal(tokens.begin() + 952, tokens.begin() + 1024, fresh.begin()), "the mapped tail of the page is committed");
    require(std::equal(tokens.begin(), tokens.begin() + 952, before.begin()), "nothing is written through a stale table entry");
    require(std::equal(tokens.begin() + 1024, tokens.end(), before.begin() + 1024), "the other pages are untouched");
    require(paged::append_committed(tokens.data(), table, 3U, index.data(), slot.sets_log2(), size, fresh.data(), 500U) == 3072U &&
            paged::append_committed(tokens.data(), table, 0U, index.data(), slot.sets_log2(), 0U, fresh.data(), 5U) == 0U,
        "a slot without a mapped page commits nothing");
    require(index != index_before, "the committed tokens were indexed");
}

void check_arena_and_rebuild() {
    paged::TokenArena arena(6U);
    std::mt19937 random(9U);
    std::vector<std::uint32_t> ha, hb;
    auto a = std::make_unique<paged::Slot>(arena, 4096U);
    paged::Slot b(arena, 4096U);
    for (std::uint32_t i = 0; i < 2500U; ++i) {  // interleaved growth: the page tables interleave
        ha.push_back(static_cast<std::uint32_t>(random() % 6U));
        hb.push_back(static_cast<std::uint32_t>(random() % 6U));
        require(a->append(ha.back()) && b.append(hb.back()), "arena append");
    }
    require(a->page_table().size() == 3U && a->page_table()[1] == 2U && b.page_table()[1] == 3U && arena.free_pages() == 0U,
        "slots interleave arena pages");
    for (std::uint32_t i = 0; i < 2500U; ++i)
        require(a->view().at(i) == ha[i] && b.view().at(i) == hb[i], "paged history returns each slot's tokens");
    for (std::uint32_t i = 0; i < 572U; ++i) require(b.append(1U), "fill the last page");
    require(b.size() == 3072U && !b.append(1U) && b.size() == 3072U, "a full arena refuses a token");
    // A truncated slot's index is the index of a slot that only ever saw the kept tokens.
    b.truncate(1800U);
    require(arena.free_pages() == 1U, "truncate releases whole pages");
    paged::TokenArena other(2U);
    paged::Slot fresh(other, 4096U);
    for (std::uint32_t i = 0; i < 1800U; ++i) require(fresh.append(hb[i]), "fresh append");
    require(std::ranges::equal(b.index(), fresh.index()), "rebuilt index equals the incremental index");
    for (std::uint32_t pending = 0; pending < 6U; ++pending) {
        const auto x = b.propose(pending, 15U), y = fresh.propose(pending, 15U);
        require(x.count == y.count && x.match_length == y.match_length && x.source_end == y.source_end &&
                std::equal(x.tokens, x.tokens + x.count, y.tokens), "same proposal through different page tables");
    }
    a.reset();
    require(arena.free_pages() == 4U, "a destroyed slot returns its pages");
    bool threw = false;
    try {
        b.truncate(5000U);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    require(threw, "truncate past the end");
}

// 1 Mi tokens of low-entropy text (a small pool of stride-aligned phrases, so few distinct index entries) with one unique
// passage near the start: the passage is found from the very end of the history, about 1 Mi tokens later.
void check_million_reach() {
    paged::TokenArena arena(paged::kHistoryMaxPages + 8U);
    paged::Slot other(arena, 8U * 1024U);
    paged::Slot slot(arena, paged::kMaxHistory);
    require(slot.index().size_bytes() == 4U * 1024U * 1024U, "a 1 Mi slot has a 4 MiB index");
    std::vector<std::uint32_t> h;
    h.reserve(paged::kMaxHistory);
    std::mt19937 random(17U);
    std::vector<std::array<std::uint32_t, 16>> phrases(64U);
    for (auto& phrase : phrases)
        for (auto& token : phrase) token = 1000U + static_cast<std::uint32_t>(random() % 2000U);
    const auto passage = unique_tokens(500000U, 64U);
    const std::uint32_t planted = 1024U, tail = 19U;
    const auto push = [&](std::uint32_t token) {
        if (h.size() % 4096U == 0U && other.size() < 8U * 1024U)  // interleave another slot's pages
            for (std::uint32_t i = 0; i < 1024U; ++i) require(other.append(i), "other slot");
        require(slot.append(token), "1 Mi append");
        h.push_back(token);
    };
    while (h.size() < paged::kMaxHistory - tail) {
        if (h.size() == planted) {
            for (const auto token : passage) push(token);
            continue;
        }
        const auto& phrase = phrases[random() % phrases.size()];
        for (std::size_t i = 0; i < phrase.size() && h.size() < paged::kMaxHistory - tail; ++i) push(phrase[i]);
    }
    for (std::uint32_t i = 0; i < tail; ++i) push(passage[i]);
    require(slot.size() == paged::kMaxHistory && slot.page_table().size() == paged::kHistoryMaxPages, "1 Mi tokens, 1,024 pages");
    require(!slot.append(1U), "the history is bounded at 1 Mi tokens");
    bool interleaved = false;
    for (std::size_t i = 1; i < slot.page_table().size(); ++i) interleaved |= slot.page_table()[i] != slot.page_table()[0] + i;
    require(interleaved, "the 1 Mi history is read through a non-contiguous page table");
    require(slot.view().at(paged::kMaxHistory - 1U) == passage[tail - 1U] && slot.view().at(planted + 63U) == passage[63],
        "paged addressing at both ends");
    const std::uint32_t pending = passage[tail];
    const auto proposal = slot.propose(pending, 15U);
    check_sound(h, pending, 15U, proposal);
    const auto all = exhaustive(h, pending);
    require(all.length == tail + 1U && all.end == planted + tail, "the exhaustive scan finds the planted passage");
    check_equals(proposal, all, "the index finds a source ~1 Mi tokens back");
    require(proposal.count == 15U && proposal.tokens[0] == passage[tail + 1U] && proposal.tokens[14] == passage[tail + 15U],
        "15 tokens are copied from the passage");
    std::cout << "1 Mi reach: source end " << proposal.source_end << ", distance "
              << (paged::kMaxHistory - proposal.source_end) << " tokens, suffix " << proposal.match_length << ", copied "
              << proposal.count << '\n';
}

// Share of the indexed positions of `h` whose entry is still in the slot's index image (exact, every position).
double indexed_share(const paged::Slot& slot, const std::vector<std::uint32_t>& h, std::uint32_t first, std::uint32_t end) {
    std::uint64_t indexed = 0, present = 0;
    const auto index = slot.index();
    for (std::uint32_t p = std::max(first, 3U) | 3U; p < end; p += 4U) {
        const auto hash = paged::trigram_hash(h[p - 2U], h[p - 1U], h[p]);
        const auto* set = index.data() + std::size_t{paged::set_of(hash, slot.sets_log2())} * 4U;
        ++indexed;
        present += std::count(set, set + 4, paged::entry_of(hash, p)) != 0;
    }
    return indexed == 0U ? 1.0 : static_cast<double>(present) / static_cast<double>(indexed);
}

// High-entropy text (every trigram distinct) that fills the slot: with the index sized from the capacity, at least 99 %
// of all sources of the history are still indexed, at every capacity from 4,096 tokens to 1 Mi, and the oldest
// sixteenth of the history is retained almost as well. Queries at several distances then find their sources.
void check_capacity_retention() {
    for (const std::uint32_t capacity : {4096U, 65536U, 262144U, 1048576U}) {
        Stream s(capacity >> paged::kHistoryPageShift);
        std::mt19937 random(23U + capacity);
        const std::uint32_t queries = capacity >= 65536U ? 200U : 20U, per_distance = queries / 5U;
        const std::uint32_t base = capacity - queries * 11U;  // the planted suffixes fill the rest
        s.h.reserve(capacity);
        for (std::uint32_t i = 0; i < base; ++i) s.append(static_cast<std::uint32_t>(random()));
        const double all = indexed_share(s.slot, s.h, 0U, base), oldest = indexed_share(s.slot, s.h, 0U, base / 16U);
        std::cout << "retention at capacity " << capacity << " (" << s.slot.index().size_bytes() / 1024U << " KiB index): "
                  << all * 100.0 << " % of all sources, " << oldest * 100.0 << " % of the oldest sixteenth\n";
        require(all >= 0.99, "a full slot of distinct trigrams keeps at least 99 % of its sources indexed");
        require(oldest >= 0.96, "the oldest sources of a full slot are retained");
        // Sources at 5 distances from the newest to the oldest part of the history.
        std::uint32_t found = 0;
        for (std::uint32_t q = 0; q < queries; ++q) {
            const std::uint32_t band = q / per_distance;  // 0 .. 4
            const std::uint32_t end = 40U + (base - 80U - queries * 24U) / 4U * (4U - band) + (q % per_distance) * 24U;
            for (std::uint32_t i = 11U; i != 0U; --i) s.append(s.h[end - i]);  // a 12-token suffix, the last one pending
            const std::uint32_t pending = s.h[end];
            const auto proposal = s.slot.propose(pending, 15U);
            check_sound(s.h, pending, 15U, proposal);
            check_equals(proposal, s.model.query(s.h, pending), "full-slot query equals the set model");
            if (proposal.match_length != 0U) {
                require(proposal.source_end == end && proposal.match_length >= 12U, "the found source is the planted one");
                ++found;
            }
            if (q % 50U == 0U) {  // the exhaustive scan always has the source
                const auto scan = exhaustive(s.h, pending);
                require(scan.end == end && scan.length >= 12U, "exhaustive scan finds the planted source");
            }
        }
        std::cout << "retention at capacity " << capacity << ": " << found << " / " << queries << " planted sources found\n";
        require(s.h.size() == capacity && !s.slot.append(1U), "the slot is full");
        require(found * 100U >= queries * 95U, "queries across the whole history find their sources");
    }
}

// The index is still a cache: a history far beyond what its index was sized for loses its oldest sources first, and
// every proposal stays sound. (A slot sized for 65,536 tokens cannot hold more; the under-sized image is built with the
// shared statements directly.)
void check_undersized_index_is_a_cache() {
    constexpr std::uint32_t log2 = 10U, length = 64U * 1024U;  // a 16 KiB index over 16 times its design capacity
    paged::TokenArena arena(64U);
    paged::Slot slot(arena, length);  // owner of the pages; its own index is not used
    std::vector<std::uint32_t> h, image(paged::index_entries(log2), 0U);
    std::mt19937 random(31U);
    for (std::uint32_t i = 0; i < length; ++i) {
        h.push_back(static_cast<std::uint32_t>(random()));
        require(slot.append(h.back()), "append");
        paged::index_position(image.data(), log2, slot.view(), i);
    }
    const auto share = [&](std::uint32_t first, std::uint32_t end) {
        std::uint64_t indexed = 0, present = 0;
        for (std::uint32_t p = std::max(first, 3U) | 3U; p < end; p += 4U) {
            const auto hash = paged::trigram_hash(h[p - 2U], h[p - 1U], h[p]);
            const auto* set = image.data() + std::size_t{paged::set_of(hash, log2)} * 4U;
            ++indexed;
            present += std::count(set, set + 4, paged::entry_of(hash, p)) != 0;
        }
        return static_cast<double>(present) / static_cast<double>(indexed);
    };
    const double newest = share(length - 2048U, length), oldest = share(0U, length / 2U);
    std::cout << "undersized index: newest 2,048 tokens " << newest * 100.0 << " %, oldest half " << oldest * 100.0 << " %\n";
    require(newest >= 0.97 && oldest <= 0.01, "an undersized index keeps the newest sources and loses the oldest");
    for (std::uint32_t q = 0; q < 200U; ++q) {
        const std::uint32_t pending = h[random() % h.size()];
        Proposal p;
        paged::propose(image.data(), log2, slot.view(), pending, 15U, p);
        check_sound(h, pending, 15U, p);
    }
}

}  // namespace

int main() {
    try {
        check_constants();
        check_index_sizing();
        check_random_streams();
        check_semantics();
        check_retirement();
        check_periodic();
        check_arbitrary_index();
        check_append_committed();
        check_arena_and_rebuild();
        check_million_reach();
        check_capacity_retention();
        check_undersized_index_is_a_cache();
    } catch (const std::exception& error) {
        std::cerr << "FAIL device_paged_lookup_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS device_paged_lookup_tests\n";
    return 0;
}
