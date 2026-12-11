// Reply slot state machine of the served speculative round (strix/serve/spec_reply_slots.hpp): alternating slots,
// out-of-order queries, an error drain over both slots, reuse only after collect, per-slot blocking-wait counts,
// and the one-slot incumbent protocol.
#include "strix/serve/spec_reply_slots.hpp"

#include <cstdio>
#include <stdexcept>

namespace {

using strix::serve::ReplySlotRing;
using State = ReplySlotRing::State;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

template <class F>
void expect_throw(F&& f, const char* what) {
    try {
        f();
    } catch (const std::logic_error&) {
        return;
    }
    expect(false, what);
}

void alternating() {
    ReplySlotRing ring{2U};
    for (unsigned round = 0; round < 8U; ++round) {
        const unsigned slot = ring.submit();
        expect(slot == round % 2U, "slots alternate");
        expect(ring.last_submitted() == slot, "last submitted");
        if (round > 0U) {
            const unsigned prev = 1U - slot;  // round N read and collected after N+1 was submitted
            expect(ring.oldest_pending() == prev, "oldest pending is round N");
            expect(ring.mark_read(prev, round % 3U == 0U), "first read counts");
            ring.collect(prev);
        }
    }
    expect(ring.reads(0U) + ring.reads(1U) == 7U, "seven reads");
    expect(ring.blocked_waits(0U) + ring.blocked_waits(1U) == 2U, "blocked waits per slot only when blocked");
}

void out_of_order() {
    ReplySlotRing ring{2U};
    const unsigned a = ring.submit(), b = ring.submit();
    // The newer reply lands first: query it, the older stays pending.
    expect(ring.mark_read(b, false), "newer read first");
    expect(ring.oldest_pending() == a, "older still pending");
    expect(!ring.mark_read(b, true), "second read of a slot is not counted");
    expect(ring.blocked_waits(b) == 0U, "a re-read never counts as a wait");
    expect_throw([&] { (void)ring.submit(); }, "both slots busy refuses a submit");
    expect(ring.mark_read(a, true), "older read");
    expect(ring.blocked_waits(a) == 1U, "older blocked once");
    ring.collect(a);
    expect(ring.submit() == a, "freed slot reused");
}

void error_drain() {
    ReplySlotRing ring{2U};
    (void)ring.submit();
    (void)ring.submit();
    ring.drop_all();
    expect(ring.state(0U) == State::free && ring.state(1U) == State::free, "drain frees both slots");
    expect(ring.oldest_pending() == ReplySlotRing::kNone, "nothing pending after drain");
    expect(ring.submit() == 0U, "drain restarts at slot 0");
    expect(ring.reads(0U) == 0U && ring.blocked_waits(1U) == 0U, "drain counts no reads");
}

void reuse_after_collect() {
    ReplySlotRing ring{2U};
    const unsigned a = ring.submit();
    (void)ring.mark_read(a, false);
    (void)ring.submit();
    expect_throw([&] { (void)ring.submit(); }, "read slot not reused before collect");
    expect_throw([&] { ring.collect(1U); }, "pending slot cannot be collected");
    ring.collect(a);
    expect(ring.submit() == a, "reused after collect");
    expect_throw([&] { ring.collect(a); }, "collect before read refused");
}

void one_slot() {
    ReplySlotRing ring{1U};
    for (unsigned round = 0; round < 4U; ++round) {
        expect(ring.submit() == 0U, "one slot");
        expect(ring.mark_read(0U, true), "synchronous read blocks");
        // no collect: the next submit takes the read slot again (incumbent protocol)
    }
    expect(ring.blocked_waits(0U) == 4U, "every synchronous read counted");
    expect_throw([] { ReplySlotRing bad{3U}; (void)bad; }, "three slots refused");
}

// A slot-less read (pick(row) of the round graph) after the no-arg wait collected its slot: a logic_error with two
// slots, always slot 0 with one.
void slotless_read_after_collect() {
    ReplySlotRing ring{2U};
    const unsigned a = ring.submit();
    (void)ring.submit();
    expect(ring.mark_read(a, false), "first read");
    expect(ring.readable_last() == a, "slot-less read while the slot is read");
    ring.collect_read();  // what the next no-arg wait does before it reads the other slot
    expect_throw([&] { (void)ring.readable_last(); }, "slot-less read after collect refused");
    ReplySlotRing one{1U};
    (void)one.submit();
    (void)one.mark_read(0U, true);
    (void)one.submit();
    expect(one.readable_last() == 0U, "one slot: slot-less read is slot 0");
}

}  // namespace

int main() {
    alternating();
    out_of_order();
    error_drain();
    reuse_after_collect();
    one_slot();
    slotless_read_after_collect();
    if (failures != 0) return 1;
    std::puts("spec reply slots: ok");
    return 0;
}
