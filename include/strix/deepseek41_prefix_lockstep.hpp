#pragma once

#include "strix/deepseek41_prefix_cache.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

// Two ranks, one prefix cache each: the lockstep of the calls that a local resource can make differ.
//
// The caches are replicas by construction (same calls, same state bytes, a logical clock). Two things are not
// functions of the calls: whether a host allocation succeeds, and what a rank's own disk holds. Left alone, a rank that
// could not store a snapshot answers the next lookup of that prefix with another entry than its peer, and a pair that
// continues from different entries is out of step for good. So both outcomes are exchanged:
//
//   insert  after the same insert on both ranks each sends what its tiers stored. A tier keeps the snapshot only when
//           both ranks stored it there; the rank that did withdraws it (lockstep_insert).
//   lookup  rank 0 sends its result with the prefill; rank 1 compares its own. Both then exchange one vote word
//           (read failed / entries differ). Entries differ: both drop every snapshot on the prompt's chain and run the
//           prompt as a miss. A read failed: both forget the disk path and run it as a miss (settle_prefix_lookup).
//
// Either way both ranks take the same hit or the same miss, and the prompt's own inserts restore what was dropped.
// The exchange is the caller's (one 64-bit word each way per insert, one vote word per lookup): this header owns the
// decisions, so the host test runs the same code the serving ranks do.
namespace strix::deepseek41 {

// ---- insert ----

// The word a rank sends after an insert: which tiers stored the snapshot, under a tag that a frame of another
// exchange would not carry (an out-of-step pair is a protocol error, never a silent agreement).
inline constexpr std::uint64_t kPrefixInsertTag = 0x5046584c4f434b00ULL;  // "PFXLOCK\0"
[[nodiscard]] constexpr std::uint64_t prefix_insert_word(PrefixInsertResult r) noexcept {
    return kPrefixInsertTag | (r.ram ? 1U : 0U) | (r.disk ? 2U : 0U);
}
[[nodiscard]] inline PrefixInsertResult prefix_insert_result(std::uint64_t word) {
    if ((word & ~std::uint64_t{0xFFU}) != kPrefixInsertTag || (word & 0xFCU) != 0U)
        throw std::runtime_error("prefix cache lockstep: the peer's insert word is not one (ranks out of step)");
    return {(word & 1U) != 0U, (word & 2U) != 0U};
}

// What both ranks keep of one insert: a tier holds the snapshot only when both stored it there.
[[nodiscard]] constexpr PrefixInsertResult prefix_insert_agreed(PrefixInsertResult mine, PrefixInsertResult peer) noexcept {
    return {mine.ram && peer.ram, mine.disk && peer.disk};
}

// Both ranks call this right after cache.insert_tiers(s, ...) returned `mine`. exchange(word) sends this rank's word and
// returns the peer's. Returns what both ranks now hold; a tier only this rank stored is withdrawn here.
template <class Exchange>
PrefixInsertResult lockstep_insert(PrefixCache& cache, const AttentionState& s, PrefixInsertResult mine, Exchange&& exchange) {
    const auto peer = prefix_insert_result(std::forward<Exchange>(exchange)(prefix_insert_word(mine)));
    const auto both = prefix_insert_agreed(mine, peer);
    cache.withdraw(s, mine.ram && !both.ram, mine.disk && !both.disk);
    return both;
}

// ---- lookup ----

// Vote bits of the prefill acknowledgement both ranks exchange after their lookups.
inline constexpr std::uint32_t kPrefixVoteReadFailed = 2U;  // a disk file of the hit did not read or verify on this rank
inline constexpr std::uint32_t kPrefixVoteDiffers = 4U;     // this rank's lookup is not the one rank 0 announced

// Rank 1: is its own lookup the entry rank 0 announced (resume, shared and chain key)?
[[nodiscard]] constexpr bool prefix_lookup_same(const PrefixLookup& mine, std::uint32_t resume, std::uint32_t shared, std::uint64_t key) noexcept {
    return mine.resume == resume && mine.shared == shared && mine.key == key;
}
[[nodiscard]] constexpr std::uint32_t prefix_lookup_vote(bool read_ok, bool same) noexcept {
    return (read_ok ? 0U : kPrefixVoteReadFailed) | (same ? 0U : kPrefixVoteDiffers);
}

enum class PrefixLookupVerdict {
    keep,    // both ranks hold the entry and read it: resume from it
    forget,  // a read failed on a rank: both forget the disk path and run the prompt as a miss
    drop     // the ranks hold other entries: both drop the prompt's snapshots and run it as a miss
};
[[nodiscard]] constexpr PrefixLookupVerdict prefix_lookup_verdict(std::uint32_t mine, std::uint32_t peer) noexcept {
    const auto votes = mine | peer;
    return (votes & kPrefixVoteDiffers) != 0U ? PrefixLookupVerdict::drop
           : (votes & kPrefixVoteReadFailed) != 0U ? PrefixLookupVerdict::forget
           : PrefixLookupVerdict::keep;
}

// Both ranks call this with their own lookup of `prompt` and the two vote words. Returns the lookup both continue
// with: `hit` when they agree, a miss otherwise (after the same repair on both ranks).
inline PrefixLookup settle_prefix_lookup(PrefixCache& cache, std::span<const std::uint32_t> prompt, std::uint8_t route,
                                         const PrefixLookup& hit, std::uint32_t mine, std::uint32_t peer) {
    switch (prefix_lookup_verdict(mine, peer)) {
    case PrefixLookupVerdict::keep: return hit;
    case PrefixLookupVerdict::forget:
        cache.forget(prompt, hit.resume, route);
        return {};
    case PrefixLookupVerdict::drop:
        cache.drop(prompt, static_cast<std::uint32_t>(prompt.size()), route);
        return {};
    }
    return {};
}

}  // namespace strix::deepseek41
