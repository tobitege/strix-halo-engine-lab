#pragma once

// Reply slots of the served speculative round (STRIX_SPEC_LAGGED_COMMIT). Each slot owns one pinned reply staging,
// one copy event and one pinned table staging, so round N+1 can be submitted while round N's reply is outstanding.
// One slot (switch off) keeps the synchronous protocol: a read slot is collected implicitly by the next submit.
// Two slots: a slot is reused only after collect(). Backend-neutral and host-testable; the device side lives in
// SpeculativeRoundGraph (src/serve/speculative_round.hpp).

#include <array>
#include <cstdint>
#include <stdexcept>

namespace strix::serve {

class ReplySlotRing {
public:
    static constexpr unsigned kMaxSlots = 2U;
    enum class State : unsigned { free, pending, read };

    explicit ReplySlotRing(unsigned slots = 1U) : count_(slots) {
        if (slots == 0U || slots > kMaxSlots) throw std::invalid_argument("reply slots: 1 or 2");
    }

    [[nodiscard]] unsigned count() const noexcept { return count_; }
    [[nodiscard]] State state(unsigned slot) const { return states_.at(checked(slot)); }

    // The slot the next submit takes. One slot: the incumbent protocol, the copy itself refuses a second flight,
    // and a read (or unread, already drained) slot is taken again implicitly.
    [[nodiscard]] unsigned next() {
        if (count_ == 1U) states_[0] = State::free;
        if (states_[head_] != State::free)
            throw std::logic_error(states_[head_] == State::pending ? "reply slot still in flight"
                                                                    : "reply slot reused before collect");
        return head_;
    }

    unsigned submit() {
        const unsigned slot = next();
        states_[slot] = State::pending;
        order_[slot] = ++sequence_;
        head_ = (head_ + 1U) % count_;
        last_submitted_ = slot;
        return slot;
    }

    // Oldest pending slot (submission order), or kNone.
    static constexpr unsigned kNone = ~0U;
    [[nodiscard]] unsigned oldest_pending() const noexcept {
        unsigned found = kNone;
        for (unsigned s = 0; s < count_; ++s)
            if (states_[s] == State::pending && (found == kNone || order_[s] < order_[found])) found = s;
        return found;
    }

    // The reply of `slot` was read; `blocked` is true only when the host really waited on its fence.
    // Returns false when the slot was already read (no second count).
    bool mark_read(unsigned slot, bool blocked) {
        auto& state = states_.at(checked(slot));
        if (state == State::read) return false;
        if (state != State::pending) throw std::logic_error("reply slot not in flight");
        state = State::read;
        last_read_ = slot;
        ++reads_[slot];
        if (blocked) ++blocked_waits_[slot];
        return true;
    }

    // The host finished reading the slot (picks, prefixes): it may be reused.
    void collect(unsigned slot) {
        auto& state = states_.at(checked(slot));
        if (state != State::read) throw std::logic_error("reply slot collected before read");
        state = State::free;
    }

    // Collect every read slot (legacy single-read callers).
    void collect_read() noexcept {
        for (unsigned s = 0; s < count_; ++s)
            if (states_[s] == State::read) states_[s] = State::free;
    }

    // An error drain: every in-flight copy was drained, every slot is free again.
    void drop_all() noexcept {
        states_.fill(State::free);
        head_ = 0U;
    }

    [[nodiscard]] unsigned last_submitted() const noexcept { return last_submitted_; }
    [[nodiscard]] unsigned last_read() const noexcept { return last_read_; }
    // The slot a slot-less pick reads (the last read). With two slots the no-arg wait collects every read slot before
    // it reads the next one, so a slot-less read is valid only while that slot is still read (not collected, not
    // reused): otherwise std::logic_error. One slot: always slot 0.
    [[nodiscard]] unsigned readable_last() const {
        if (count_ > 1U && states_[last_read_] != State::read)
            throw std::logic_error("slot-less reply read after its slot was collected");
        return last_read_;
    }
    [[nodiscard]] std::uint64_t reads(unsigned slot) const { return reads_.at(checked(slot)); }
    [[nodiscard]] std::uint64_t blocked_waits(unsigned slot) const { return blocked_waits_.at(checked(slot)); }

private:
    [[nodiscard]] unsigned checked(unsigned slot) const {
        if (slot >= count_) throw std::out_of_range("reply slot");
        return slot;
    }

    unsigned count_;
    unsigned head_ = 0U, last_submitted_ = 0U, last_read_ = 0U;
    std::uint64_t sequence_ = 0U;
    std::array<State, kMaxSlots> states_{State::free, State::free};
    std::array<std::uint64_t, kMaxSlots> order_{}, reads_{}, blocked_waits_{};
};

}  // namespace strix::serve
