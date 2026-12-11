#pragma once

// Served counters of the resident staged-window commits (kv_row_append.hpp). One process-wide tally, read by the
// cohort decoder's strix-spec-commit/v1 receipt, so a served run shows how its speculative windows were committed:
//   full      the whole window was kept (the append is published as is)
//   taped     a strict prefix of a taped window (convolution history rebuilt from checkpoint + tape, no replay)
//   replayed  a strict prefix of an untaped window (checkpoint restore + a serial replay of the kept rows of that lane)
//   rejected  nothing kept (keep == 0)
// resident_taped counts the device-rebuilt taped prefixes published by publish_resident_tape (chained resident
// commits that never reach commit_staged); each is also counted above as full or taped.
// replay_ns is the host wall clock of the replay callbacks (launch + any synchronisation they do), not device time.
// Counting only: no decision reads these values.

#include <atomic>
#include <chrono>
#include <cstdint>

namespace strix::session {

struct StagedCommitCounters {
    std::atomic<std::uint64_t> full{0U}, taped{0U}, replayed{0U}, rejected{0U}, replay_ns{0U}, resident_taped{0U};

    void count(unsigned keep, unsigned rows, bool taped_window) noexcept {
        auto& slot = keep == 0U ? rejected : keep >= rows ? full : taped_window ? taped : replayed;
        slot.fetch_add(1U, std::memory_order_relaxed);
    }
    void count_resident_tape(unsigned keep, unsigned rows) noexcept {
        count(keep, rows, true);
        resident_taped.fetch_add(1U, std::memory_order_relaxed);
    }
    void add_replay(std::chrono::steady_clock::duration wall) noexcept {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(wall).count();
        replay_ns.fetch_add(ns > 0 ? static_cast<std::uint64_t>(ns) : 0U, std::memory_order_relaxed);
    }
};

[[nodiscard]] inline StagedCommitCounters& staged_commit_counters() noexcept {
    static StagedCommitCounters counters;
    return counters;
}

}  // namespace strix::session
