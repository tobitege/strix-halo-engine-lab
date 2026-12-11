#pragma once
// Replay epoch ring of a recorded exchange round (pair decode, any engine).
//
// A recorded round (a native graph) carries relative message numbers. Its first node loads the round's sequence base
// from host-mapped memory into device memory, and every producer / consumer of the round adds that base. With one base
// word the host may not publish the base of epoch t + 1 until the device has loaded the base of epoch t, so the host
// had to wait for every round. The ring removes that wait:
//
//   - the host publishes the base of epoch e in word (e mod kReplayRingEpochs), each on its own 64-byte line;
//   - the device keeps its own epoch counter (device memory, advanced by the load node of every launched round), so a
//     recorded node needs no per-epoch address: launch k of the stream always reads word (k mod kReplayRingEpochs);
//   - the host holds at most kReplayRunAhead epochs whose jobs the progress worker has not completed. Word
//     (e mod 4) is rewritten by epoch e + 4, and by then every epoch up to e + 2 is complete, hence loaded.
//
// The ledger below is the host half: admission, the word of the next epoch and the completion bound of each epoch. It
// holds no device state and no atomics; the owner passes the progress worker's completion count.
#include "strix/dist/deadline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::dist {

inline constexpr unsigned kReplayRingEpochs = 4;   // base words (host-mapped)
inline constexpr unsigned kReplayRunAhead = 2;     // launched epochs the host may hold before one completes
inline constexpr std::size_t kReplayRingStride = 8;  // u64 words between two bases: one 64-byte line each
static_assert(kReplayRunAhead + 2U <= kReplayRingEpochs);

// Word index of epoch `epoch`'s base, for a ring whose first word is `first`.
[[nodiscard]] constexpr std::size_t replay_ring_word(std::size_t first, std::uint64_t epoch) noexcept {
    return first + static_cast<std::size_t>(epoch % kReplayRingEpochs) * kReplayRingStride;
}

// Host job slots of a channel that replays rounds of `epoch_jobs` messages: every ring epoch with its CRC seal, and
// never fewer than 512.
[[nodiscard]] constexpr std::size_t replay_job_capacity(std::size_t epoch_jobs) noexcept {
    return std::max<std::size_t>(512U, std::size_t{kReplayRingEpochs} * (epoch_jobs + 1U));
}

class ReplayRing {
public:
    enum class State : std::uint8_t { free = 0, prepared = 1, launched = 2 };
    struct Epoch {
        std::uint64_t id = 0;        // launch number on the stream (0 based); the device loads word id mod 4
        std::uint64_t base = 0;      // sequence base: message k of the round is sequence base + k
        std::uint64_t messages = 0;
        std::uint64_t end_job = 0;   // host job count after its last job (payloads and seal)
        State state = State::free;
    };

    // Launched epochs whose last host job the progress worker has not completed (`jobs_done`: its completion count).
    [[nodiscard]] constexpr unsigned outstanding(std::uint64_t jobs_done) const noexcept {
        unsigned n = 0;
        for (const auto& e : epochs_) n += e.state == State::launched && e.end_job > jobs_done ? 1U : 0U;
        return n;
    }
    [[nodiscard]] constexpr bool prepared() const noexcept { return prepared_; }
    // A new epoch may publish its base: none is half published and the run-ahead bound leaves room.
    [[nodiscard]] constexpr bool can_prepare(std::uint64_t jobs_done) const noexcept {
        return !prepared_ && outstanding(jobs_done) < kReplayRunAhead;
    }
    // Reserves the next epoch and returns it; the owner stores `base` in word replay_ring_word(first, id) before the
    // round is launched. Throws if can_prepare() would refuse it.
    constexpr Epoch prepare(std::uint64_t base, std::uint64_t messages, std::uint64_t jobs_done) {
        if (!can_prepare(jobs_done)) throw std::logic_error("replay ring: epoch prepared beyond the run-ahead bound");
        Epoch& e = epochs_[next_ % kReplayRingEpochs];
        // Unreachable under the bound (see the header); kept as the invariant the ring exists for.
        if (e.state == State::launched && e.end_job > jobs_done)
            throw std::logic_error("replay ring: base word still owned by a running epoch");
        e = Epoch{next_, base, messages, 0, State::prepared};
        prepared_ = true;
        return e;
    }
    // The prepared round was launched and its jobs posted: `end_job` is the host job count after them.
    constexpr void launch(std::uint64_t end_job) {
        if (!prepared_) throw std::logic_error("replay ring: launch without a prepared epoch");
        Epoch& e = epochs_[next_ % kReplayRingEpochs];
        e.end_job = end_job;
        e.state = State::launched;
        prepared_ = false;
        ++next_;
    }
    // The prepared round was never launched (the device did not advance its counter): the epoch number is reused.
    constexpr void abandon() noexcept {
        if (!prepared_) return;
        epochs_[next_ % kReplayRingEpochs].state = State::free;
        prepared_ = false;
    }
    [[nodiscard]] constexpr std::uint64_t launched() const noexcept { return next_; }
    [[nodiscard]] constexpr const Epoch& slot(std::uint64_t epoch) const noexcept { return epochs_[epoch % kReplayRingEpochs]; }

private:
    std::array<Epoch, kReplayRingEpochs> epochs_{};
    std::uint64_t next_ = 0;
    bool prepared_ = false;
};

// Admission of a recorded round of `messages` jobs on a host job queue of `queue` slots, `jobs_posted` jobs posted.
// Only two causes refuse a round for good: the round (with its CRC seal) does not fit the queue at all, or an epoch is
// already half published. A shortage of completions is never a refusal: the queue lacks room for the round and its
// seal, or kReplayRunAhead epochs still have jobs the progress worker has not completed. The owner's own bound counts
// rounds it has harvested from the device stream, and the worker counts a round only after its last job and seal, so
// the worker may lag a harvested round by those jobs. A refused prepare makes the caller discard its recorded graph
// for good (exec::submit_graph retires it), so the shortage is waited out, polling `done()` (the worker's completion
// count) until `deadline`; `stop()` ends the wait early (it may throw the owner's failure instead).
enum class ReplayAdmission : std::uint8_t {
    admitted = 0,   // the ring may prepare the epoch now
    never = 1,      // the round cannot be prepared at this boundary: the caller falls back (and may discard the graph)
    timed_out = 2,  // completions did not arrive by the deadline (or stop() ended the wait): a transport failure
};
template <class Done, class Stop, class Pause>
[[nodiscard]] ReplayAdmission await_replay_admission(const ReplayRing& ring, std::uint64_t jobs_posted, std::uint64_t queue,
                                                     std::uint64_t messages, std::chrono::steady_clock::time_point deadline,
                                                     Done&& done, Stop&& stop, Pause&& pause) {
    if (ring.prepared() || messages == 0 || messages >= queue) return ReplayAdmission::never;
    const auto ready = [&] {
        const std::uint64_t completed = done();
        return jobs_posted - completed < queue - messages && ring.can_prepare(completed);
    };
    return wait_until(deadline, ready, stop, pause) ? ReplayAdmission::admitted : ReplayAdmission::timed_out;
}

}  // namespace strix::dist
