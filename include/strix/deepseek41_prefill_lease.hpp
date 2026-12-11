#pragma once

// Transport lease of the deepseek41 device prefill: which progress owner drives the pair transport during a prefill
// run, and what happens to the Channel between runs. Host only: the prefill binds it to its Channel and communicator,
// the tests to recorders.
//
// The communicator and a Channel must never progress the same transport together. A run that takes the lease has the
// communicator relinquish the transport (between complete exchanges), drives every exchange of the run through the
// Channel and yields at the end, after the Channel has drained: from then on the communicator owns the transport
// again. A drained Channel is idle (its progress thread waits for a job and does not touch the transport), so it may
// stay resident between runs:
//
//   per-run     the Channel is created at the acquire and destroyed at the yield (STRIX_DS41_PREFILL_LEASE=1).
//   persistent  the Channel of the first leased run is kept and reused by the next ones: one registration of its
//               slots and one progress thread for the whole session (also STRIX_DS41_PREFILL_LEASE_PERSIST=1).
//
// The two ranks pair their Channels explicitly, never by assuming symmetric outcomes. At the start of every leased run,
// while the communicator still owns the transport, each rank offers its peer (one control exchange, Offer) the
// generation of the Channel it could reuse and whether this run persists; both compute the same Pairing from the two
// offers. A resident Channel is reused only when both ranks persist and offer the same nonzero generation; otherwise
// both discard what they hold and make a fresh Channel of the next generation (the max of both ranks' latest, plus
// one), which is also the Channel's wire epoch. So a rank that ended its last run without a drain (an exception, a
// cancellation), released its Channel, or runs another form, makes its peer start fresh too at the next run, instead of
// pairing a fresh sequence against a resident one (a validation failure at best, the drain deadline at worst); and a
// stale peer is refused by the trailer's epoch at its first message. A resident Channel is also bound to the transport,
// stream and rank it was made on (Binding): offered on any other, it is discarded first. A run that ends without a
// drained Channel discards it on both forms: its wire state is unknown. In-run failures are unchanged: a peer already
// inside the run waits for its own deadline, as on the per-run form.

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace strix::deepseek41::prefill_lease {

struct Request {
    bool requested = false;    // STRIX_DS41_PREFILL_LEASE=1 (and not the baseline)
    bool persist = false;      // STRIX_DS41_PREFILL_LEASE_PERSIST=1
    bool distributed = false;  // the run exchanges with the other rank
    bool task = false;         // a PrefillTask owns the run: it parks at unit boundaries with other communicator users between
};

struct Decision {
    bool requested = false, effective = false, persistent = false;
    const char* reason = "off";  // off | not-distributed | task-transport-ownership | draft-channel | persistent-channel
    [[nodiscard]] constexpr bool operator==(const Decision& o) const noexcept {
        return requested == o.requested && effective == o.effective && persistent == o.persistent;
    }
};

// persist without requested is nothing: the lease is the switch, persistence its form.
[[nodiscard]] constexpr Decision resolve(const Request& r) noexcept {
    if (!r.requested) return {false, false, false, "off"};
    if (r.task) return {true, false, false, "task-transport-ownership"};
    if (!r.distributed) return {true, false, false, "not-distributed"};
    return {true, true, r.persist, r.persist ? "persistent-channel" : "draft-channel"};
}

struct Counters {
    std::uint64_t acquires = 0;  // leased runs
    std::uint64_t creates = 0;   // Channels made
    std::uint64_t reuses = 0;    // leased runs on a resident Channel
    std::uint64_t yields = 0;    // leases returned to the communicator with the Channel drained
    std::uint64_t discards = 0;  // Channels destroyed (per-run yields, unclean ends, a decision that stops persisting)
    std::uint64_t rebinds = 0;   // resident Channels discarded because the transport, stream or rank changed
    std::uint64_t unpaired = 0;  // resident Channels discarded because the peer could not reuse the same generation
    [[nodiscard]] constexpr bool operator==(const Counters&) const noexcept = default;
};

// The transport, stream and rank a Channel is made on: a resident Channel is reused on the same binding only.
struct Binding {
    const void* transport = nullptr;
    const void* stream = nullptr;
    std::uint32_t rank = 0;
    [[nodiscard]] constexpr bool operator==(const Binding&) const noexcept = default;
};

// What one rank tells its peer at the start of a leased run (three words on the wire).
struct Offer {
    std::uint64_t resident = 0;    // generation of the Channel this rank can reuse now (0: none)
    std::uint64_t latest = 0;      // the highest generation this rank has made or agreed
    std::uint64_t persistent = 0;  // 1: this run's decision keeps the Channel resident
    [[nodiscard]] constexpr std::array<std::uint64_t, 3> wire() const noexcept { return {resident, latest, persistent}; }
    [[nodiscard]] static constexpr Offer from_wire(const std::array<std::uint64_t, 3>& w) noexcept { return {w[0], w[1], w[2]}; }
    [[nodiscard]] constexpr bool operator==(const Offer&) const noexcept = default;
};

struct Pairing {
    bool reuse = false;
    std::uint64_t generation = 0;  // the Channel both ranks use for this run (its wire epoch)
    const char* reason = "first";  // reuse | first | per-run | persist-mismatch | generation-mismatch
    [[nodiscard]] constexpr bool operator==(const Pairing& o) const noexcept { return reuse == o.reuse && generation == o.generation; }
};

// The same answer on both ranks: pair(a, b) == pair(b, a) for every pair of offers (also the reason).
[[nodiscard]] constexpr Pairing pair(const Offer& mine, const Offer& peer) noexcept {
    const bool both_persist = mine.persistent != 0U && peer.persistent != 0U;
    if (both_persist && mine.resident != 0U && mine.resident == peer.resident) return {true, mine.resident, "reuse"};
    const std::uint64_t next = std::max(mine.latest, peer.latest) + 1U;
    if ((mine.persistent != 0U) != (peer.persistent != 0U)) return {false, next, "persist-mismatch"};
    if (!both_persist) return {false, next, "per-run"};
    if (mine.resident == 0U && peer.resident == 0U) return {false, next, "first"};
    return {false, next, "generation-mismatch"};
}

// Who owns the transport, and the resident Channel. One ledger per prefill instance.
template <class Channel>
class Ledger {
public:
    Ledger() = default;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    // Start of a run, phase 1 (both ranks, before any transport changes hands): what this rank offers its peer. Not
    // effective: nothing (the run keeps the communicator; no exchange). A resident Channel on another binding is
    // discarded here and offered as none.
    [[nodiscard]] Offer offer(const Decision& decision, const Binding& binding) {
        if (leased_) throw std::logic_error("deepseek41 prefill lease: offer while the Channel holds the transport");
        offered_ = false;
        if (!decision.effective) return {};
        if (channel_ && !(binding_ == binding)) {
            discard();
            ++counters_.rebinds;
        }
        mine_ = {channel_ && decision.persistent ? generation_ : 0U, latest_, decision.persistent ? 1U : 0U};
        binding_offered_ = binding;
        offered_ = true;
        return mine_;
    }

    // Phase 2, with the peer's offer. Not effective: the communicator keeps the transport, nullptr. Effective:
    // `relinquish()` has the communicator give up the transport, then the resident Channel is reused when the pairing
    // says so, or `make(generation)` (-> std::unique_ptr<Channel>) creates one of the agreed generation. The Channel is
    // touched only after the communicator has let go; if either callback throws, the ledger is not leased.
    template <class Relinquish, class Make>
    [[nodiscard]] Channel* acquire(const Decision& decision, const Offer& peer, Relinquish&& relinquish, Make&& make) {
        if (leased_) throw std::logic_error("deepseek41 prefill lease: acquire while the Channel holds the transport");
        if (!decision.effective) return nullptr;
        if (!offered_ || mine_.persistent != (decision.persistent ? 1U : 0U))
            throw std::logic_error("deepseek41 prefill lease: acquire without this run's offer");
        offered_ = false;
        last_ = pair(mine_, peer);
        latest_ = std::max(latest_, last_.generation);
        std::forward<Relinquish>(relinquish)();
        if (!last_.reuse && channel_) {
            discard();
            ++counters_.unpaired;
        }
        if (last_.reuse) {
            ++counters_.reuses;
        } else {
            channel_ = std::forward<Make>(make)(last_.generation);
            if (!channel_) throw std::logic_error("deepseek41 prefill lease: no Channel was made");
            generation_ = last_.generation;
            binding_ = binding_offered_;
            ++counters_.creates;
        }
        persistent_ = decision.persistent;
        leased_ = true;
        ++counters_.acquires;
        return channel_.get();
    }

    // End of a run that acquired (a no-op otherwise). drained: the Channel completed its drain, so the communicator
    // may progress the transport again; the Channel stays resident on a persistent lease. Not drained, or a per-run
    // lease: the Channel is destroyed here (its destructor ends its own progress).
    void yield(bool drained) noexcept {
        if (!leased_) return;
        leased_ = false;
        if (drained) ++counters_.yields;
        if (!drained || !persistent_) discard();
    }

    // Drop a resident Channel (teardown, an error path, or before another owner rebuilds the transport). Never while
    // leased. The peer learns of it at the next leased run (this rank offers no generation) and starts fresh too.
    void reset() {
        if (leased_) throw std::logic_error("deepseek41 prefill lease: reset while the Channel holds the transport");
        offered_ = false;
        if (channel_) discard();
    }
    // reset() where throwing is not an option (destructors, catch blocks): false, and nothing dropped, while leased.
    bool reset_if_idle() noexcept {
        if (leased_) return false;
        offered_ = false;
        if (channel_) discard();
        return true;
    }

    [[nodiscard]] bool leased() const noexcept { return leased_; }      // the Channel owns the transport now
    [[nodiscard]] bool resident() const noexcept { return channel_ != nullptr; }
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return channel_ ? generation_ : 0U; }  // of the resident Channel
    [[nodiscard]] const Pairing& last_pairing() const noexcept { return last_; }

private:
    void discard() noexcept {
        channel_.reset();
        ++counters_.discards;
    }
    std::unique_ptr<Channel> channel_;
    std::uint64_t generation_ = 0, latest_ = 0;
    Binding binding_, binding_offered_;
    Offer mine_;
    Pairing last_;
    bool leased_ = false, persistent_ = false, offered_ = false;
    Counters counters_;
};

// Returns the lease at scope exit; drained() marks the clean end. Declare it before the Channel's users so that they
// are destroyed first.
template <class Channel>
class Scope {
public:
    explicit Scope(Ledger<Channel>& ledger) noexcept : ledger_(ledger) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { ledger_.yield(drained_); }
    void drained() noexcept { drained_ = true; }

private:
    Ledger<Channel>& ledger_;
    bool drained_ = false;
};

}  // namespace strix::deepseek41::prefill_lease
