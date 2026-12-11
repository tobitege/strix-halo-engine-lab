// Host proof of the greedy reply freshness contract: with one allocation poison and
// strictly increasing epochs, a reply slot that a call did not write (omitted finish or
// omitted readback, on the first or any later call) is never accepted as current.
#include "strix/greedy_reply_contract.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
struct alignas(8) Reply {
    std::uint64_t epoch, position;
    std::uint32_t token, status;
    std::uint64_t execution_identity;
};
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
namespace gr = strix::greedy_reply;

// Device slot + pinned host copy, as the HIP owner keeps them.
struct Slot {
    Reply device{}, host{};
    std::uint64_t last_epoch = 0, identity;
    explicit Slot(std::uint64_t id) : identity(id) { device = gr::allocation_poison<Reply>(id); }
    // Returns true when the call publishes a token.
    bool call(std::uint64_t epoch, std::uint64_t position, bool finish, bool readback) {
        if (!gr::admits_epoch(epoch, last_epoch)) return false;
        last_epoch = epoch;
        host = gr::allocation_poison<Reply>(identity);
        if (finish) device = Reply{epoch, position, 7U, 0U, identity};
        if (readback) host = device;
        return gr::current(host, epoch, position, identity);
    }
};
} // namespace

int main() {
    constexpr std::uint64_t id = 0x1234'5678'9abc'def0ULL;
    static_assert(!gr::admits_epoch(gr::unwritten_epoch, 0));
    static_assert(gr::admits_epoch(1, 0) && !gr::admits_epoch(1, 1) && !gr::admits_epoch(1, 2));
    // The poison is never current, for any epoch, position or identity.
    for (std::uint64_t e : {0ULL, 1ULL, 2ULL, ~0ULL})
        for (std::uint64_t p : {0ULL, 42ULL, ~0ULL})
            require(!gr::current(gr::allocation_poison<Reply>(id), e, p, id), "poison accepted");
    require(!gr::current(Reply{0, 0, 0, 0, id}, 0, 0, id), "unwritten epoch accepted");
    // Every omitted-stage pattern, on the first call and after published calls.
    for (int first_fault = 0; first_fault < 2; ++first_fault)
        for (int after = 0; after < 4; ++after) {
            Slot slot(id);
            std::uint64_t epoch = 0, position = 100;
            for (int i = 0; i < after; ++i) require(slot.call(++epoch, position++, true, true), "normal call failed");
            const bool finish = first_fault != 0, readback = first_fault == 0;
            require(!slot.call(++epoch, position, finish, readback), "omitted stage published a stale reply");
            // A same-position retry with a fresh epoch must not see the previous reply either.
            require(!slot.call(++epoch, position, false, true), "retry accepted previous reply");
        }
    // Replayed or reused epochs are refused before any device work.
    Slot slot(id);
    require(slot.call(5, 0, true, true), "first call failed");
    require(!slot.call(5, 1, true, true) && !slot.call(4, 1, true, true), "reused epoch admitted");
    std::puts("greedy reply contract: PASS");
    return 0;
}
