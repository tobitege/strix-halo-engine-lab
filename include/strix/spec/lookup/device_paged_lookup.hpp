#pragma once
// Paged-history trigram lookup drafter: a per-slot 4-way set-associative trigram index over the committed tokens of
// one stream, held in pages up to 1 Mi tokens. The index is sized from the slot's token capacity: the set count is the
// capacity / 4 rounded up to a power of two (2^10 .. 2^18 sets of 16 bytes), so the index costs 4 bytes per token of
// capacity at a power-of-two capacity and up to just under 8 in between (4,097 tokens: 32 KiB), never less than
// 16 KiB nor more than 4 MiB. One set of statements for the host and for the device kernels
// (src/spec/lookup/device_paged_lookup_hip.hpp); every statement is integer arithmetic, so the two agree bit for bit.
//
// History. Committed tokens only (prompt + verified output), position p at tokens[page_table[p >> 10] * 1024 + p % 1024].
// The pending token (selected by the target, not yet appended) extends the query only.
//
// Index. 2^sets_log2 sets of 4 ways of one 32-bit entry. Every position p with p % 4 == 3 inserts the trigram
// (h[p-2], h[p-1], h[p]) into its set: the ways shift by one, the new entry takes way 0, the oldest of the set leaves.
// An entry is (11-bit tag << 21) | (p + 1); 0 is empty, and an entry whose position field is 0 is never a source.
//
// Sizing. sets_log2 is a runtime value of the slot arena, chosen once from the token capacity of its slots
// (sets_log2_for): sets = the power of two at or above capacity / 4, between 2^10 and 2^18. That is one way per indexed
// position of a full slot:
//   capacity  4,096 tokens   1,024 sets   16 KiB
//            65,536         16,384       256 KiB
//           262,144         65,536         1 MiB
//         1,048,576        262,144         4 MiB
// On a history of distinct trigrams that fills the capacity a set receives 1 insertion on average and keeps its 4 newest,
// so about 99.6 % of all sources are still indexed (about 98 % of the very oldest). Low-entropy text repeats trigrams;
// a repeated trigram keeps its 4 newest sources.
//
// Query, with n committed tokens and q = history + pending (q[n] = pending). A source end e <= n - 2 matches with
// length L(e) = the number of i >= 0 with h[e - i] == q[n - i] (counted up to max_suffix). The four probes
// j = 0 .. 3 look up the query trigram ending at q[n - j]; an entry at position p gives the candidate e = p + j. A
// candidate needs L(e) >= 6. Among the candidates the longest L wins and the newest e breaks ties (no agreement
// between sources is required).
//
// Copy. The proposal is the continuation of the source in the stream the match predicts: with x = history + pending +
// the proposal itself, token k of the proposal is x[e + 1 + k], for min(room, copy cap) tokens. While e + 1 + k < n
// that is a committed token; past the committed end the copy overlaps its own output (the match says the stream
// repeats with period n - e, and the copy continues that period). Repeated tokens, tables and repeated lines therefore
// get the full copy from the newest source, which is the tie winner and has only period - 1 committed tokens after it.
// A matched lane always proposes min(room, cap) tokens, so a lane with any verify room retires from the neural
// drafter with a full proposal (retire_matched_lanes, min_copy = 1).
//
// Coverage. Every e with L(e) >= 6 has exactly one indexed position in e - 3 .. e whose trigram lies inside the matched
// suffix (min_suffix = 3 + stride - 1 is the reason for 6), so the query finds the longest / newest match of the whole
// history as long as that entry is still in its set. Older sources are found while their set has seen fewer than 4
// later insertions and are otherwise missed: the index is a cache, and a miss only costs a draft.
//
// Exactness. A proposal is a draft. The target verifies every drafted token (greedy prefix match on its own logits), so
// emitted ids equal lookup off for any index content: the query bounds every position it takes from the index before
// it reads history, so an arbitrary index image (never cleared, or corrupted) yields real matches or none. The index
// reads committed tokens only: rejected drafts need no rollback.
//
// Verify window. The copy cap is 15 tokens up to 4 lanes and 7 beyond (copy_cap). The verify pass of the incumbent
// lookup drafters holds 8 rows (strix/spec/lookup/index.hpp max_draft = 7), so a binding takes the 15-token cap only
// with a verify window of 16 rows (anchor + 15) and otherwise passes room <= 7.
//
// Place in the lookup family. This is the paged owner of the suffix-copy drafters, not a further family beside them.
// It is unbound and off. On the first receipt that shows it winning, the history-copy drafter
// (strix/spec/lookup/history_copy.hpp) re-binds to this owner and its 2,048-token ring store and its own proposal
// statements are deleted in that change set; the context and n-gram drafters (mtp_context_draft.hpp,
// mtp_ngram_draft.hpp, index.hpp) keep their owners until their own receipts, and the same rule applies to them.
#include "strix/session/paged_kv_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAGED_LOOKUP_HD __host__ __device__
#else
#define STRIX_PAGED_LOOKUP_HD
#endif

namespace strix::lookup {

inline constexpr std::string_view device_paged_lookup_identity = "paged-trigram-lookup-v1";

// Opt-in until a receipt shows it winning on a model (the history-copy drafter then re-binds here, see above).
enum class PagedLookupMode { off, on };
inline constexpr PagedLookupMode paged_lookup_default = PagedLookupMode::off;
inline PagedLookupMode parse_paged_lookup_mode(std::string_view value) {
    if (value.empty() || value == "off") return PagedLookupMode::off;
    if (value == "on") return PagedLookupMode::on;
    throw std::invalid_argument("paged lookup mode must be off or on");
}

namespace paged {

inline constexpr std::uint32_t kMaxHistory = 1U << 20U;       // tokens of one slot
inline constexpr std::uint32_t kHistoryPageShift = 10U;
inline constexpr std::uint32_t kHistoryPageTokens = 1U << kHistoryPageShift;
inline constexpr std::uint32_t kHistoryMaxPages = kMaxHistory >> kHistoryPageShift;  // 1,024 table entries
inline constexpr std::uint32_t kWays = 4U;
inline constexpr std::uint32_t kMinSetsLog2 = 10U;             // 16 KiB index
inline constexpr std::uint32_t kMaxSetsLog2 = 18U;             // 4 MiB index
inline constexpr std::uint32_t kStride = 4U;                   // indexed positions: p % 4 == 3
inline constexpr std::uint32_t kProbes = kStride;
inline constexpr std::uint32_t kCandidates = kProbes * kWays;  // 16
inline constexpr std::uint32_t kMinSuffix = 6U;
inline constexpr std::uint32_t kMaxSuffix = 64U;               // matched-length report cap
inline constexpr std::uint32_t kMaxCopy = 15U;
inline constexpr std::uint32_t kPositionBits = 21U;            // p + 1 <= 2^20
inline constexpr std::uint32_t kPositionMask = (1U << kPositionBits) - 1U;
inline constexpr std::uint32_t kTagBits = 32U - kPositionBits;  // top hash bits
static_assert(kMaxSetsLog2 + kTagBits <= 32U, "the set bits (low) and the tag bits (top) of the hash are disjoint");
static_assert(kMinSuffix == 3U + kStride - 1U, "every match of the minimum length holds one indexed trigram");
static_assert(kMaxHistory <= kPositionMask);

// Copy bound of one lane by cohort width: 15 tokens up to 4 lanes, 7 beyond (the verify rows a lane owns shrink).
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t copy_cap(std::uint32_t lanes) noexcept {
    return lanes <= 4U ? kMaxCopy : 7U;
}

[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t trigram_hash(std::uint32_t a, std::uint32_t b,
    std::uint32_t c) noexcept {
    std::uint32_t x = a * 0x9e3779b1U;
    x = (x ^ (x >> 15U)) + b * 0x85ebca77U;
    x = (x ^ (x >> 13U)) + c * 0xc2b2ae3dU;
    x ^= x >> 16U;
    x *= 0x7feb352dU;
    x ^= x >> 15U;
    return x;
}
// Index size of a slot arena whose slots hold at most `capacity_tokens` tokens: at least one way per indexed position
// (exactly one at a power-of-two capacity; the set count rounds up, so up to just under two in between).
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t sets_log2_for(std::uint64_t capacity_tokens) noexcept {
    std::uint32_t log2 = kMinSetsLog2;
    while (log2 < kMaxSetsLog2 && (std::uint64_t{kStride} << log2) < capacity_tokens) ++log2;
    return log2;
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr bool valid_sets_log2(std::uint32_t sets_log2) noexcept {
    return sets_log2 >= kMinSetsLog2 && sets_log2 <= kMaxSetsLog2;
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t index_entries(std::uint32_t sets_log2) noexcept {
    return kWays << sets_log2;
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t index_bytes(std::uint32_t sets_log2) noexcept {
    return index_entries(sets_log2) * 4U;
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t set_of(std::uint32_t hash, std::uint32_t sets_log2) noexcept {
    return hash & ((1U << sets_log2) - 1U);
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t tag_of(std::uint32_t hash) noexcept { return hash >> kPositionBits; }
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr std::uint32_t entry_of(std::uint32_t hash, std::uint32_t position) noexcept {
    return (tag_of(hash) << kPositionBits) | (position + 1U);
}
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr bool indexed(std::uint32_t position) noexcept {
    return position % kStride == kStride - 1U;
}

// The committed tokens of one slot.
struct HistoryView {
    const std::uint32_t* tokens = nullptr;      // token arena
    const std::uint32_t* page_table = nullptr;  // arena page of positions [1024 i, 1024 i + 1024)
    std::uint32_t size = 0;

    [[nodiscard]] STRIX_PAGED_LOOKUP_HD std::uint32_t at(std::uint32_t position) const noexcept {
        return tokens[(std::size_t{page_table[position >> kHistoryPageShift]} << kHistoryPageShift) +
                      (position & (kHistoryPageTokens - 1U))];
    }
    // q[i]: the history extended by the pending token at i == size.
    [[nodiscard]] STRIX_PAGED_LOOKUP_HD std::uint32_t query(std::uint32_t i, std::uint32_t pending) const noexcept {
        return i == size ? pending : at(i);
    }
};

// Insert the trigram that ends at committed position `position` (indexed(position), position >= 2).
STRIX_PAGED_LOOKUP_HD inline void insert(std::uint32_t* index, std::uint32_t sets_log2, std::uint32_t a, std::uint32_t b,
    std::uint32_t c, std::uint32_t position) noexcept {
    const std::uint32_t hash = trigram_hash(a, b, c);
    std::uint32_t* set = index + std::size_t{set_of(hash, sets_log2)} * kWays;
    for (std::uint32_t way = kWays - 1U; way != 0U; --way) set[way] = set[way - 1U];
    set[0] = entry_of(hash, position);
}
// Position `position` (== the size before it) has just been committed to `history` (size already counts it).
STRIX_PAGED_LOOKUP_HD inline void index_position(std::uint32_t* index, std::uint32_t sets_log2, const HistoryView& history,
    std::uint32_t position) noexcept {
    if (indexed(position) && position >= 2U)
        insert(index, sets_log2, history.at(position - 2U), history.at(position - 1U), history.at(position), position);
}
// Commit up to `count` tokens to a slot of `size` tokens whose table maps `mapped_pages` pages: the tokens are written
// and indexed in order. Stops at the 1 Mi bound and at the first position whose page is not mapped (a table entry past
// the mapped pages is stale and may name another slot's page). Returns the new size.
[[nodiscard]] STRIX_PAGED_LOOKUP_HD inline std::uint32_t append_committed(std::uint32_t* tokens,
    const std::uint32_t* page_table, std::uint32_t mapped_pages, std::uint32_t* index, std::uint32_t sets_log2,
    std::uint32_t size, const std::uint32_t* fresh, std::uint32_t count) noexcept {
    for (std::uint32_t i = 0; i < count && size < kMaxHistory && (size >> kHistoryPageShift) < mapped_pages; ++i) {
        tokens[(std::size_t{page_table[size >> kHistoryPageShift]} << kHistoryPageShift) +
               (size & (kHistoryPageTokens - 1U))] = fresh[i];
        ++size;
        index_position(index, sets_log2, HistoryView{tokens, page_table, size}, size - 1U);
    }
    return size;
}

struct Candidate {
    std::uint32_t length = 0;  // 0: no match
    std::uint32_t end = 0;     // source position aligned with the pending token
};
// Longest suffix first, newest source on a tie.
[[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr bool better(const Candidate& a, const Candidate& b) noexcept {
    return a.length > b.length || (a.length == b.length && a.length != 0U && a.end > b.end);
}

// L(end): matched suffix length of source end `end` (end <= size - 2), counted up to kMaxSuffix.
[[nodiscard]] STRIX_PAGED_LOOKUP_HD inline std::uint32_t suffix_length(const HistoryView& history, std::uint32_t pending,
    std::uint32_t end) noexcept {
    std::uint32_t length = 0;
    while (length < kMaxSuffix && length <= end &&
           history.at(end - length) == history.query(history.size - length, pending))
        ++length;
    return length;
}

// Candidate of (probe, way): probe j reads the set of the query trigram ending at q[size - j].
// Safe for any index content: the position an entry names is bounded before history is read.
[[nodiscard]] STRIX_PAGED_LOOKUP_HD inline Candidate evaluate(const std::uint32_t* index, std::uint32_t sets_log2,
    const HistoryView& history, std::uint32_t pending, std::uint32_t probe, std::uint32_t way) noexcept {
    const std::uint32_t n = history.size;
    if (n < probe + 2U) return {};
    const std::uint32_t last = n - probe;
    const std::uint32_t hash = trigram_hash(history.query(last - 2U, pending), history.query(last - 1U, pending),
        history.query(last, pending));
    const std::uint32_t entry = index[std::size_t{set_of(hash, sets_log2)} * kWays + way];
    const std::uint32_t stored = entry & kPositionMask;  // position + 1
    if (stored == 0U || (entry >> kPositionBits) != tag_of(hash)) return {};  // empty, or not an entry insert() writes
    const std::uint32_t end = stored - 1U + probe;  // < 2^21 + 3: no wrap
    if (end + 2U > n) return {};  // needs one committed token after the source
    const std::uint32_t length = suffix_length(history, pending, end);
    if (length < kMinSuffix) return {};
    return {length, end};
}

struct Proposal {
    std::uint32_t tokens[kMaxCopy]{};
    std::uint32_t count = 0;
    std::uint32_t match_length = 0;  // L of the chosen source (0: no proposal)
    std::uint32_t source_end = 0;
};

// The copy of a chosen candidate: min(room, kMaxCopy) tokens of x[end + 1 ..], x = history + pending + the proposal
// (an overlapping copy past the committed end, as the header states).
STRIX_PAGED_LOOKUP_HD inline void copy(const HistoryView& history, std::uint32_t pending, const Candidate& best,
    std::uint32_t room, Proposal& out) noexcept {
    out.count = 0U;
    out.match_length = best.length;
    out.source_end = best.end;
    if (best.length == 0U) return;
    const std::uint32_t rows = room < kMaxCopy ? room : kMaxCopy;
    for (std::uint32_t k = 0; k < rows; ++k) {
        const std::uint32_t at = best.end + 1U + k;  // best.end <= size - 2, so at - size - 1 < k
        out.tokens[k] = at < history.size ? history.at(at) : (at == history.size ? pending : out.tokens[at - history.size - 1U]);
    }
    out.count = rows;
}

// One query: the reduction of the 16 candidates in (probe, way) order, then the copy.
STRIX_PAGED_LOOKUP_HD inline void propose(const std::uint32_t* index, std::uint32_t sets_log2, const HistoryView& history,
    std::uint32_t pending, std::uint32_t room, Proposal& out) noexcept {
    Candidate best;
    for (std::uint32_t c = 0; c < kCandidates; ++c) {
        const Candidate candidate = evaluate(index, sets_log2, history, pending, c / kWays, c % kWays);
        if (better(candidate, best)) best = candidate;
    }
    copy(history, pending, best, room, out);
}

// Lanes whose lookup proposal is long enough leave the neural drafter's batch before it runs. One rule for a single
// stream (lanes == 1) and for a served cohort. min_copy = 1 is the rule: a matched lane proposes min(room, cap) tokens
// (the copy is never cut short by the committed end), so every matched lane with verify room carries a full proposal.
// More than kMaxLanes lanes is refused whole: the result is not valid() and names no lane (neither matched nor neural).
inline constexpr std::uint32_t kMaxLanes = 64U;
inline constexpr std::uint32_t kLaneCountRefused = 0xffffffffU;
struct LaneRetirement {
    std::uint64_t matched = 0;            // bit l: lane l drafts from its proposal
    std::uint32_t neural[kMaxLanes]{};    // lanes the neural drafter still serves, ascending
    std::uint32_t neural_count = 0;       // kLaneCountRefused: the lane count was refused

    [[nodiscard]] STRIX_PAGED_LOOKUP_HD constexpr bool valid() const noexcept { return neural_count != kLaneCountRefused; }
};
[[nodiscard]] STRIX_PAGED_LOOKUP_HD inline LaneRetirement retire_matched_lanes(const Proposal* proposals,
    std::uint32_t lanes, std::uint32_t min_copy = 1U) noexcept {
    LaneRetirement out;
    if (lanes > kMaxLanes) {
        out.neural_count = kLaneCountRefused;
        return out;
    }
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        if (proposals[lane].count >= min_copy && proposals[lane].count != 0U) out.matched |= std::uint64_t{1U} << lane;
        else out.neural[out.neural_count++] = lane;
    }
    return out;
}

// ---- host owners (the oracle of the device kernels; also the bulk builder of a prompt's images) -----------------------
// Token arena shared by the slots of a cohort: pages of 1,024 tokens, lowest free id first.
class TokenArena {
public:
    explicit TokenArena(std::uint32_t capacity_pages)
        : free_(capacity_pages), tokens_(std::size_t{capacity_pages} << kHistoryPageShift, 0U) {}
    [[nodiscard]] const std::uint32_t* data() const noexcept { return tokens_.data(); }
    [[nodiscard]] std::uint32_t* data() noexcept { return tokens_.data(); }
    [[nodiscard]] std::uint32_t free_pages() const noexcept { return free_.free(); }
    [[nodiscard]] std::uint32_t used_pages() const noexcept { return free_.used(); }
    [[nodiscard]] std::size_t bytes() const noexcept { return tokens_.size() * sizeof(std::uint32_t); }
    [[nodiscard]] std::uint32_t acquire() { return free_.acquire(); }
    void release(std::uint32_t page) { free_.release(page); }

private:
    session::paged_kv::PageFreeList free_;
    std::vector<std::uint32_t> tokens_;
};

// One slot: its page table, its index image and its size. The images are what a device slot holds byte for byte.
// capacity_tokens bounds the slot (at most 1 Mi) and sizes its index (sets_log2_for).
class Slot {
public:
    Slot(TokenArena& arena, std::uint32_t capacity_tokens)
        : arena_(&arena), capacity_(capacity_tokens), sets_log2_(sets_log2_for(capacity_tokens)),
          index_(index_entries(sets_log2_), 0U) {
        if (capacity_tokens == 0U || capacity_tokens > kMaxHistory)
            throw std::invalid_argument("paged lookup: slot capacity must be 1 .. 1 Mi tokens");
    }
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() { release_pages(); }

    // False (nothing appended) at the slot capacity or when the arena has no page left.
    [[nodiscard]] bool append(std::uint32_t token) {
        if (size_ == capacity_) return false;
        if ((size_ & (kHistoryPageTokens - 1U)) == 0U && (size_ >> kHistoryPageShift) == table_.size()) {
            if (arena_->free_pages() == 0U) return false;
            table_.push_back(arena_->acquire());
        }
        arena_->data()[(std::size_t{table_[size_ >> kHistoryPageShift]} << kHistoryPageShift) +
                       (size_ & (kHistoryPageTokens - 1U))] = token;
        ++size_;
        index_position(index_.data(), sets_log2_, view(), size_ - 1U);
        return true;
    }
    // Returns the number appended.
    std::size_t append(std::span<const std::uint32_t> tokens) {
        std::size_t done = 0;
        while (done < tokens.size() && append(tokens[done])) ++done;
        return done;
    }
    // Keep the first `size` tokens (a restored shorter prefix): the index is rebuilt from them.
    void truncate(std::uint32_t size) {
        if (size > size_) throw std::out_of_range("paged lookup: truncate past the end");
        size_ = size;
        while (table_.size() > ((std::size_t{size} + kHistoryPageTokens - 1U) >> kHistoryPageShift)) {
            arena_->release(table_.back());
            table_.pop_back();
        }
        std::fill(index_.begin(), index_.end(), 0U);
        const auto history = view();
        for (std::uint32_t p = 0; p < size_; ++p) index_position(index_.data(), sets_log2_, history, p);
    }
    void clear() { truncate(0U); }

    [[nodiscard]] Proposal propose(std::uint32_t pending, std::uint32_t room) const noexcept {
        Proposal out;
        paged::propose(index_.data(), sets_log2_, view(), pending, room, out);
        return out;
    }
    [[nodiscard]] HistoryView view() const noexcept { return {arena_->data(), table_.data(), size_}; }
    [[nodiscard]] std::uint32_t size() const noexcept { return size_; }
    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t sets_log2() const noexcept { return sets_log2_; }
    [[nodiscard]] std::span<const std::uint32_t> index() const noexcept { return index_; }
    [[nodiscard]] std::span<const std::uint32_t> page_table() const noexcept { return table_; }

private:
    void release_pages() noexcept {
        for (const auto page : table_) arena_->release(page);
        table_.clear();
    }
    TokenArena* arena_;
    std::uint32_t capacity_ = 0, sets_log2_ = kMinSetsLog2;
    std::vector<std::uint32_t> index_;
    std::vector<std::uint32_t> table_;
    std::uint32_t size_ = 0;
};

// Lookup round of a cohort (or of one stream: one lane): each lane's proposal at the cohort's copy cap, bounded by the
// lane's own room, and the lanes left for the neural drafter.
inline LaneRetirement propose_lanes(std::span<const Slot* const> slots, std::span<const std::uint32_t> pending,
    std::span<const std::uint32_t> room, std::span<Proposal> proposals, std::uint32_t min_copy = 1U) {
    const auto lanes = static_cast<std::uint32_t>(slots.size());
    if (lanes > kMaxLanes || pending.size() != lanes || room.size() != lanes || proposals.size() != lanes)
        throw std::invalid_argument("paged lookup: lane spans");
    const std::uint32_t cap = copy_cap(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane)
        proposals[lane] = slots[lane]->propose(pending[lane], room[lane] < cap ? room[lane] : cap);
    return retire_matched_lanes(proposals.data(), lanes, min_copy);
}

}  // namespace paged
}  // namespace strix::lookup

#undef STRIX_PAGED_LOOKUP_HD
