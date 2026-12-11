// Host tests of the shared dispatch keepalive (include/strix/device/dispatch_keepalive.hpp): the policy parser, no
// tick while disarmed, ticks at about the period while armed, nested scopes, a failing backend stops ticking without
// affecting the owner, destruction while armed joins.
#include "strix/device/dispatch_keepalive.hpp"
#include "strix/device/dispatch_keepalive_lifecycle.hpp"
#include "strix/device/dispatch_keepalive_owner.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using strix::device::DispatchKeepalive;
using strix::device::resolve_dispatch_keepalive;

void policy_test() {
    require(resolve_dispatch_keepalive(25U, nullptr).period_us == 25U, "unset: backend default");
    require(resolve_dispatch_keepalive(25U, "").period_us == 25U, "empty: backend default");
    require(std::string(resolve_dispatch_keepalive(25U, nullptr).source) == "backend", "unset source");
    const auto off = resolve_dispatch_keepalive(25U, "0");
    require(!off.on() && std::string(off.source) == "STRIX_DISPATCH_KEEPALIVE_US", "0 = off, from the switch");
    require(resolve_dispatch_keepalive(0U, "40").period_us == 40U, "explicit period");
    require(!resolve_dispatch_keepalive(0U, nullptr).on(), "backend without a default: off");
    for (const char* bad : {"x", "25us", "-1", "1001"}) {
        bool threw = false;
        try { (void)resolve_dispatch_keepalive(25U, bad); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "invalid period accepted");
    }
    require(strix::device::keepalive_receipt(resolve_dispatch_keepalive(40U, nullptr)) == "dispatch keepalive: period=40us (default)",
            "receipt (default)");
    require(strix::device::keepalive_receipt(off) == "dispatch keepalive: off (STRIX_DISPATCH_KEEPALIVE_US)", "receipt (off)");
}

struct CountTick {
    std::atomic<unsigned>* count;
    unsigned fail_after = 0;  // 0 = never fails
    bool operator()() {
        const unsigned n = count->fetch_add(1U) + 1U;
        return fail_after == 0U || n < fail_after;
    }
};

void arm_test() {
    using namespace std::chrono_literals;
    std::atomic<unsigned> count{0};
    DispatchKeepalive<CountTick> k(200us, CountTick{&count});
    std::this_thread::sleep_for(20ms);
    require(count.load() == 0U, "ticked while disarmed");
    {
        const auto outer = k.scope();
        {
            const auto inner = k.scope();
            std::this_thread::sleep_for(10ms);
        }
        std::this_thread::sleep_for(30ms);  // the outer scope still arms it
    }
    const unsigned armed = count.load();
    // 40 ms armed at 200 us = 200 periods; a loaded host may run late, never in a burst (no catch-up).
    require(armed >= 20U && armed <= 215U, "tick count while armed outside [20, 215]");
    std::this_thread::sleep_for(5ms);
    const unsigned settled = count.load();
    require(settled <= armed + 1U, "ticked after the last scope ended");
    std::this_thread::sleep_for(20ms);
    require(count.load() == settled, "ticked while disarmed after a scope");
    require(k.ticks() == count.load() && !k.failed(), "tick accounting");
}

void failure_and_teardown_test() {
    using namespace std::chrono_literals;
    std::atomic<unsigned> count{0};
    {
        DispatchKeepalive<CountTick> k(100us, CountTick{&count, 3U});
        const auto scope = k.scope();
        std::this_thread::sleep_for(20ms);
        require(k.failed() && count.load() == 3U, "a refused tick did not stop the ticker");
        // destroyed while armed: the destructor joins
    }
    std::atomic<unsigned> other{0};
    {
        DispatchKeepalive<CountTick> k(100us, CountTick{&other});
        const auto scope = k.scope();
        std::this_thread::sleep_for(2ms);
    }
    const unsigned after = other.load();
    std::this_thread::sleep_for(5ms);
    require(other.load() == after, "ticked after destruction");
    bool threw = false;
    try { DispatchKeepalive<CountTick> k(0us, CountTick{&count}); } catch (const std::invalid_argument&) { threw = true; }
    require(threw, "zero period accepted");
}

}  // namespace

// SDK-free handle (dispatch_keepalive_owner.hpp): no owner = an empty lease; an owner's leases arm the shared
// keepalive and nest, and the last release disarms it (the shared scope under the handle).
void owner_lease_test() {
    require(!strix::device::lease_dispatch_keepalive(nullptr), "a lease without an owner must be empty");
    struct Owner final : strix::device::DispatchKeepaliveOwner {
        std::atomic<std::uint64_t> ticks{0};
        DispatchKeepalive<std::function<bool()>> keepalive{std::chrono::microseconds(200), [this] { ++ticks; return true; }};
        std::shared_ptr<void> lease() override {
            return std::make_shared<DispatchKeepalive<std::function<bool()>>::Scope>(keepalive.scope());
        }
    } owner;
    {
        const auto outer = strix::device::lease_dispatch_keepalive(&owner);
        {
            const auto inner = strix::device::lease_dispatch_keepalive(&owner);
            require(outer && inner, "an owner returned an empty lease");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (owner.ticks.load() < 3U && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(owner.ticks.load() >= 3U, "the outer lease stopped ticking when the nested one was released");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto after = owner.ticks.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(owner.ticks.load() == after, "the keepalive ticked after the last lease was released");
}

// Request-lifecycle binding shared by the plain CLI, the HTTP single and the HTTP cohort routes
// (dispatch_keepalive_lifecycle.hpp): the lease is taken once on entering the one-live-request regime, held across
// steps (never re-taken per step), released when the cohort grows or empties; STRIX_DISPATCH_KEEPALIVE_US=0 means no
// owner and so no lease on any route; an explicit period reaches the owner on every route.
struct CountingOwner final : strix::device::DispatchKeepaliveOwner {
    std::uint32_t period_us = 0;
    int live_leases = 0;
    int leases = 0;
    std::shared_ptr<void> lease() override {
        ++leases;
        ++live_leases;
        return std::shared_ptr<void>(this, [](CountingOwner* self) { --self->live_leases; });
    }
};

// A stand-in backend factory with the HIP shape: policy from the switch text over the HIP default (40 us), no owner when off.
std::unique_ptr<strix::device::DispatchKeepaliveLifecycle> open_with(const char* env, CountingOwner** out) {
    return strix::device::open_dispatch_keepalive([&](std::string* receipt) -> std::unique_ptr<strix::device::DispatchKeepaliveOwner> {
        const auto policy = resolve_dispatch_keepalive(40U, env);
        *receipt = strix::device::keepalive_receipt(policy);
        if (!policy.on()) { *out = nullptr; return nullptr; }
        auto owner = std::make_unique<CountingOwner>();
        owner->period_us = policy.period_us;
        *out = owner.get();
        return owner;
    });
}

void lifecycle_test() {
    using strix::device::dispatch_keepalive_lease_wanted;
    require(!dispatch_keepalive_lease_wanted(0) && dispatch_keepalive_lease_wanted(1) && !dispatch_keepalive_lease_wanted(2) &&
            !dispatch_keepalive_lease_wanted(64), "lease regime: exactly one live request");
    // Plain CLI request: live(1) ... live(0) = one lease.
    {
        CountingOwner* owner = nullptr;
        auto cli = open_with(nullptr, &owner);
        require(cli->enabled() && owner && owner->period_us == 40U, "default period reaches the owner");
        cli->live(1);
        require(cli->armed() && owner->live_leases == 1, "CLI request leases");
        cli->live(0);
        require(!cli->armed() && owner->live_leases == 0 && owner->leases == 1, "CLI request releases, one lease");
    }
    // HTTP single: one lease per request, none between requests.
    {
        CountingOwner* owner = nullptr;
        auto http = open_with("25", &owner);
        require(owner && owner->period_us == 25U, "explicit period applies to the served route");
        for (int request = 0; request < 3; ++request) { http->live(1); http->live(0); }
        require(owner->leases == 3 && owner->live_leases == 0, "single route: a lease per request, released after each");
    }
    // HTTP cohort: held across steps at C1, never re-armed per step, dropped at C2+, re-taken on return to C1.
    {
        CountingOwner* owner = nullptr;
        auto cohort = open_with(nullptr, &owner);
        for (int step = 0; step < 50; ++step) cohort->live(1);  // 50 steps at C1 (reported before and after each step)
        require(owner->leases == 1 && cohort->armed(), "C1 steps hold one lease, no per-step arming");
        cohort->live(2);
        require(!cohort->armed() && owner->live_leases == 0, "growing beyond one request releases");
        for (int step = 0; step < 10; ++step) cohort->live(3);
        require(owner->leases == 1, "cohort steps never lease");
        cohort->live(1);
        require(cohort->armed() && owner->leases == 2, "back to one request leases again");
        cohort->live(0);
        require(!cohort->armed() && owner->live_leases == 0, "an empty cohort releases");
        cohort->live(1);
        cohort.reset();  // destruction releases the lease before the owner
    }
    // STRIX_DISPATCH_KEEPALIVE_US=0: no owner, nothing is ever leased, on every route.
    {
        CountingOwner* owner = nullptr;
        auto off = open_with("0", &owner);
        require(!off->enabled() && owner == nullptr, "0 yields no owner");
        off->live(1);
        require(!off->armed() && off->leases_taken() == 0U, "0 never leases");
        require(off->receipt() == "dispatch keepalive: off (STRIX_DISPATCH_KEEPALIVE_US)", "off receipt names the switch");
    }
}

int main() try {
    policy_test();
    arm_test();
    failure_and_teardown_test();
    owner_lease_test();
    lifecycle_test();
    std::puts("dispatch keepalive host tests: PASS (policy, disarmed, armed period, nested scopes, refusal, teardown, owner leases, request lifecycle)");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dispatch keepalive host tests: FAIL: %s\n", e.what());
    return 1;
}
