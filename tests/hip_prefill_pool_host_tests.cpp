#include "hip_prefill_pool.hpp"
#include "serve/prefill_scratch_arena.hpp"
#include "strix/device/completion_wait.hpp"
#include <array>
#include <iostream>
#include <thread>

namespace {
void expect(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "expected capacity/device rejection");
}
struct FakeClock {
    using time_point = std::chrono::time_point<FakeClock, std::chrono::microseconds>;
    static inline unsigned reads = 0;
    static time_point now() { return time_point{std::chrono::microseconds{reads++}}; }
};

void completion_policy() {
    using strix::device::wait_for_completion;
    using namespace std::chrono_literals;
    enum Status { ready, pending, failure };
    unsigned probes = 0, blocks = 0;
    const auto block = [&] { ++blocks; return ready; };
    const auto query = [&] { return ++probes == 2U ? ready : pending; };
    expect(wait_for_completion<FakeClock>(0us, pending, query, block) == ready &&
        probes == 0U && blocks == 1U && FakeClock::reads == 0U, "disabled polling changed the wait");
    expect(wait_for_completion<FakeClock>(5us, pending, query, block) == ready &&
        probes == 2U && blocks == 1U, "ready query still blocked");
    const auto never = [&] { ++probes; return pending; };
    FakeClock::reads = 0;
    expect(wait_for_completion<FakeClock>(3us, pending, never, block) == ready &&
        probes == 5U && blocks == 2U, "polling overran the budget or skipped its fallback");
    expect(wait_for_completion<FakeClock>(5us, pending, [] { return failure; }, block) == failure &&
        blocks == 2U, "query error was hidden by a blocking retry");
    expect(wait_for_completion<FakeClock>(1us, pending, never, [] { return failure; }) == failure,
        "blocking failure was hidden");
}

void release_policy() {
    using strix::device::CompletionVisibility;
    using strix::device::completion_visibility;
    using strix::device::wait_for_completion;
    using namespace std::chrono_literals;
    static_assert(completion_visibility(true, false) == CompletionVisibility::query);
    static_assert(completion_visibility(true, true) == CompletionVisibility::native);
    static_assert(completion_visibility(false, false) == CompletionVisibility::native);
    static_assert(completion_visibility(false, true) == CompletionVisibility::native);
    enum Status { ready, pending, failure };
    for (const auto visibility : {CompletionVisibility::query, CompletionVisibility::native}) {
        const bool native = visibility == CompletionVisibility::native;
        const auto confirm = [&](Status s) { return native && s == ready; };
        unsigned probes = 0, blocks = 0;
        const auto block = [&] { ++blocks; return ready; };
        FakeClock::reads = 0;
        expect(wait_for_completion<FakeClock>(0us, pending, [&] { ++probes; return ready; }, block, confirm) == ready &&
            probes == 0U && blocks == 1U && FakeClock::reads == 0U, "release policy changed the disabled wait");
        expect(wait_for_completion<FakeClock>(5us, pending, [&] { return ++probes == 2U ? ready : pending; }, block,
            confirm) == ready && blocks == (native ? 2U : 1U), "release policy skipped or added the native barrier");
        expect(wait_for_completion<FakeClock>(5us, pending, [] { return failure; }, block, confirm) == failure &&
            blocks == (native ? 2U : 1U), "release policy hid a query error behind its barrier");
        expect(wait_for_completion<FakeClock>(5us, pending, [] { return ready; }, [] { return failure; }, confirm) ==
            (native ? failure : ready), "release policy hid the native barrier's failure");
    }
}

void view_identity() {
    using strix::serve::prefill_csr_generation;
    constexpr std::uint64_t routed = 0x1234U;
    constexpr std::uint32_t full_rows = 64U;
    int stream{};
    strix::serve::PrefillScratchArena arena;
    bool rejected = false;
    try { (void)arena.view(routed, full_rows, full_rows, 4096U); } catch (const std::logic_error&) { rejected = true; }
    expect(rejected, "view was taken before the slab was reserved");
    // A cancelled first request (capture) leaves no slab; the next request reserves it.
    prefill_mock::capturing = true;
    rejected = false;
    try { (void)arena.reserve(&stream, 4096U); } catch (const std::logic_error&) { rejected = true; }
    prefill_mock::capturing = false;
    expect(rejected, "arena reserved during capture");
    const auto lease = arena.reserve(&stream, 4096U);
    const auto full = arena.view(routed, full_rows, full_rows, 4096U);
    expect(full.base == reinterpret_cast<std::uintptr_t>(lease.get()) && full.bytes == 4096U &&
        full.generation == (routed ^ (std::uint64_t{1} << 63U)), "full view lost the slab identity");
    std::array<std::uint64_t, 7> tails{};
    for (std::uint32_t i = 0; i < tails.size(); ++i) {
        const auto rows = 8U * (i + 1U);
        const auto bytes = 512U * (i + 1U);
        const auto tail = arena.view(routed, rows, full_rows, bytes);
        // Full -> tail: same slab, its own bytes and identity, equal to the eager per-row slot.
        expect(tail.base == full.base && tail.bytes == bytes && tail.generation != full.generation &&
            tail.generation == prefill_csr_generation(routed, rows, full_rows), "tail view aliases the full identity");
        for (std::uint32_t j = 0; j < i; ++j) expect(tails[j] != tail.generation, "two tail shapes share one identity");
        tails[i] = tail.generation;
        // Reuse, and tail -> full -> tail: identities depend only on shape and routed generation.
        const auto again = arena.view(routed, rows, full_rows, bytes);
        const auto back = arena.view(routed, full_rows, full_rows, 4096U);
        expect(again.generation == tail.generation && again.base == tail.base && back.generation == full.generation,
            "reused view changed its identity");
    }
    // A restarted owner brings a new routed generation and so new identities.
    expect(arena.view(routed + 1U, 8U, full_rows, 512U).generation != tails[0] &&
        arena.view(routed + 1U, full_rows, full_rows, 4096U).generation != full.generation,
        "restarted owner kept a stale identity");
    for (const auto& [rows, bytes] : {std::pair{0U, 512U}, std::pair{72U, 512U}, std::pair{8U, 8192U},
                                      std::pair{8U, 0U}, std::pair{1U << 23U, 512U}}) {
        rejected = false;
        try { (void)arena.view(routed, rows, rows == (1U << 23U) ? rows : full_rows, bytes); }
        catch (const std::logic_error&) { rejected = true; }
        expect(rejected, "view exceeded its rows or slab");
    }
}

void elastic_arena() {
    const auto allocations = prefill_mock::allocations.load();
    const auto frees = prefill_mock::frees.load();
    int stream{}, other_stream{};
    std::shared_ptr<void> lease;
    {
        strix::serve::PrefillScratchArena arena;
        expect(prefill_mock::allocations == allocations, "arena allocated before demand");
        prefill_mock::capturing = true;
        bool rejected = false;
        try { (void)arena.reserve(&stream, 4096U); } catch (const std::logic_error&) { rejected = true; }
        expect(rejected && prefill_mock::allocations == allocations, "arena allocated during capture");
        prefill_mock::capturing = false;
        prefill_mock::fail_alloc = true;
        rejects([&] { (void)arena.reserve(&stream, 4096U); });
        prefill_mock::fail_alloc = false;
        lease = arena.reserve(&stream, 4096U);
        expect(lease.get() == arena.reserve(&stream, 512U).get() &&
            lease.get() == arena.reserve(&stream, 4096U).get(), "request replaced the arena");
        expect(prefill_mock::allocations == allocations + 1U, "arena allocated a second time");
        for (const auto& [target, bytes] : {std::pair{&stream, 8192U}, std::pair{&other_stream, 4096U}}) {
            rejected = false;
            try { (void)arena.reserve(target, bytes); } catch (const std::logic_error&) { rejected = true; }
            expect(rejected, "arena accepted another stream or capacity");
        }
    }
    expect(prefill_mock::frees == frees, "arena released a leased address");
    lease.reset();
    expect(prefill_mock::frees == frees + 1U, "arena leaked its drained slab");
}

void exercise(std::uint32_t maximum) {
    strix::HipPrefillPoolOwner owner;
    strix::HipPrefillPool image;
    const auto allocation_count = prefill_mock::allocations.load();
    rejects([&] { (void)image.get(16U, "unreserved"); });
    const auto setup = [&] {
        owner.setup(maximum, [&] {
            (void)image.get(owner.rows() * sizeof(unsigned), "image", true, true);
        });
    };
    // Concurrent setup is serialized; exactly one maximum-sized allocation is exposed.
    std::array<std::thread, 4> threads;
    for (auto& thread : threads) thread = std::thread(setup);
    for (auto& thread : threads) thread.join();
    expect(prefill_mock::allocations == allocation_count + 1U, "setup allocated more than once");
    const auto capacity = strix::known_prefill_pool_rows(maximum);
    expect(owner.rows() == capacity, "historical floor or configured maximum changed");
    auto* image_ptr = static_cast<unsigned*>(image.get(capacity * sizeof(unsigned), "image"));
    expect(image_ptr[capacity - 1U] == 0U, "setup initialization missed retained tail");
    // Poison the actual full reservation, then model large/small/large submissions.
    (void)hipMemset(image_ptr, 0xa5, capacity * sizeof(unsigned));
    const auto generation = image.generation();
    for (const auto rows : {maximum, 16U, maximum}) {
        expect(owner.rows(rows) == capacity, "a smaller call lowered high-water capacity");
        expect(image.get(rows * sizeof(unsigned), "image") == image_ptr, "submission changed the poisoned allocation");
        expect(image_ptr[rows - 1U] == 0xa5a5a5a5U, "submission consumed an unpoisoned replacement");
        expect(image.generation() == generation, "allocation generation changed through submission");
    }
    owner.setup(16U, [] { throw std::runtime_error("repeat setup must not reserve again"); });
    expect(owner.rows(maximum) == capacity, "tail setup lowered the shared high-water capacity");
    owner.setup(maximum, [] { throw std::runtime_error("largest owner setup must remain idempotent"); });
    expect(image.get(owner.rows() * sizeof(unsigned), "after tail setup") == image_ptr &&
        image_ptr[capacity - 1U] == 0xa5a5a5a5U && image.generation() == generation,
        "tail setup changed the retained extent, allocation or contents");
    rejects([&] { (void)owner.rows(capacity + 1U); });
    rejects([&] { (void)image.get((capacity + 1U) * sizeof(unsigned), "oversized"); });

    prefill_mock::device = 1;
    rejects([&] { (void)owner.rows(16U); });
    rejects([&] { owner.setup(maximum, [] {}); });
    rejects([&] { (void)image.get(16U, "other device"); });
    prefill_mock::device = 0;
    expect(prefill_mock::allocations == allocation_count + 1U && prefill_mock::frees == 0U,
        "execution allocated, replaced or freed scratch");
}
}
int main() try {
    const strix::PrefillStageReservation copy_stage{8192U, 262144U, 4U, 0, false};
    expect(copy_stage.fits({2048U, 32768U, 4U, 0, false}), "copy-wide plus group reservation fits");
    expect(!copy_stage.fits({16384U, 262144U, 4U, 0, false}), "larger group declines optional ring");
    expect(!copy_stage.fits({8192U, 262144U, 4U, 0, true}), "compact mismatch declines optional ring");
    expect(!copy_stage.fits({8192U, 524288U, 4U, 0, false}), "context mismatch declines optional ring");
    expect(!copy_stage.fits({8192U, 262144U, 8U, 0, false}), "ratio mismatch declines optional ring");
    expect(!copy_stage.fits({8192U, 262144U, 4U, 1, false}), "device mismatch declines optional ring");
    exercise(2048U);
    exercise(8192U);
    exercise(16384U);
    exercise(8224U);
    expect(strix::known_prefill_pool_rows(8224U) == 8704U, "512-row band capacity");
    strix::HipPrefillPoolOwner copy_wide;
    strix::HipPrefillPool image;
    copy_wide.setup(8192U, [&] { (void)image.get(copy_wide.rows(), "copy-wide", true); });
    const auto* previous = image.get(8192U, "copy-wide");
    copy_wide.setup(16384U, [&] { (void)image.get(copy_wide.rows(), "group", true); });
    expect(copy_wide.rows() == 16384U && image.generation() == 2U, "later group setup grows at setup");
    expect(image.get(16384U, "group") != previous, "growth replaces scratch only during setup");
    completion_policy();
    elastic_arena();
    release_policy();
    view_identity();
    std::cout << "prefill pool and completion wait host contracts PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
}
