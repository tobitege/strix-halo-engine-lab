// Residency policy of repacked weight images (include/strix/core/pack_residency.hpp): the budget rule, no
// eviction on a cyclic layer order (the decode round), scratch fallback past the budget, epoch release.
#include "strix/core/pack_residency.hpp"
#include "strix/core/q8_lane_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

struct Key {
    std::uintptr_t weights = 0;
    std::uint32_t width = 0, outputs = 0;
    bool operator==(const Key&) const = default;
};

using strix::core::PackResidencyBudget;
using strix::core::ResidentPackTable;

void test_budget_rule() {
    constexpr std::uint64_t gib = 1ULL << 30U;
    check(PackResidencyBudget::budget_for(64U * gib, PackResidencyBudget::kAuto) == 4U * gib, "auto budget = free / 16");
    check(PackResidencyBudget::budget_for(64U * gib, 0U) == 0U, "override 0 turns residency off");
    check(PackResidencyBudget::budget_for(0U, 1536U) == 1536ULL << 20U, "override requests a budget in MiB");
    check(PackResidencyBudget::budget_for(0U, PackResidencyBudget::kAuto - 1U) == PackResidencyBudget::kAuto, "huge override saturates");
    PackResidencyBudget b;
    check(!b.admit(1U), "nothing admitted before the budget is resolved");
    b.resolve_capacity(1600U, 1600U, 0U, PackResidencyBudget::kAuto);
    b.resolve_capacity(1U << 30U, 1U << 30U, 0U, PackResidencyBudget::kAuto);
    check(b.budget() == 100U, "first resolution wins");
    check(!b.admit(0U), "empty image is not admitted");
    check(b.admit(60U) && b.admit(40U) && !b.admit(1U), "admission stops exactly at the budget");
    b.release(40U);
    check(b.used() == 60U && b.admit(40U), "release returns bytes");
}

void test_capacity_plan() {
    constexpr std::uint64_t mib = 1U << 20U;
    PackResidencyBudget b;
    check(!b.resolved() && !b.can_admit(1U) && !b.admit(1U), "first use cannot spend pending DSpark or KV commitments");

    b.resolve_capacity(2048U * mib, 1024U * mib, 768U * mib, 4096U);
    check(b.budget() == 256U * mib, "UMA host availability and headroom cap even an explicit override");
    check(!b.admit(256U * mib + 1U) && b.admit(256U * mib), "a whole image must fit the grant");
    b.release(256U * mib);
    check(b.admit(256U * mib), "failed allocation returns its grant");

    b.defer_until_capacity();
    check(!b.admit(1U), "a pending plan cannot allocate more images");
    b.resolve_capacity(512U * mib, 4096U * mib, 512U * mib, PackResidencyBudget::kAuto);
    check(b.budget() == b.used() && !b.admit(1U), "the device limit preserves all remaining headroom");
    b.release(256U * mib);

    const auto fresh_grant = [](std::uint64_t host_available, std::uint64_t override_mib) {
        PackResidencyBudget fresh;
        fresh.defer_until_capacity();
        fresh.resolve_capacity(1024U * mib, host_available, 128U * mib, override_mib);
        return fresh.budget();
    };
    check(fresh_grant(1024U * mib, PackResidencyBudget::kAuto) == 64U * mib, "automatic share still bounds the grant");
    check(fresh_grant(0U, 128U) == 0U, "missing UMA observation declines residency");
    check(fresh_grant(1024U * mib, 0U) == 0U, "explicit off declines even with room");
}

// Replays a decode-like schedule: `rounds` passes over `layers` matrices of `bytes` each, resident first, then two LRU
// scratch slots (the incumbent cache). Returns the number of repacks.
std::uint64_t replay(std::uint64_t budget_bytes, unsigned layers, unsigned rounds, std::uint64_t bytes, bool residency) {
    PackResidencyBudget budget;
    budget.resolve_capacity(budget_bytes, budget_bytes, 0U, residency ? budget_bytes >> 20U : 0U);
    ResidentPackTable<Key> table;
    struct Slot { Key key; bool valid = false; std::uint64_t used = 0; } slots[2];
    std::uint64_t clock = 0, packs = 0;
    std::vector<int> storage(layers);
    for (unsigned r = 0; r < rounds; ++r)
        for (unsigned l = 0; l < layers; ++l) {
            const Key key{reinterpret_cast<std::uintptr_t>(&storage[l]), 2048U, 12288U};
            if (table.find(key, 0U)) continue;
            bool hit = false;
            for (auto& s : slots)
                if (s.valid && s.key == key) { s.used = ++clock; hit = true; }
            if (hit) continue;
            ++packs;
            if (budget.admit(bytes)) { table.add(key, &storage[l], bytes, 0U); continue; }
            Slot& s = slots[0].used <= slots[1].used ? slots[0] : slots[1];
            s = Slot{key, true, ++clock};
        }
    return packs;
}

void test_cyclic_schedule() {
    constexpr std::uint64_t mib = 1ULL << 20U, image = 27U * mib;
    // Incumbent: two slots over 30 layers miss on every call.
    check(replay(0U, 30U, 4U, image, false) == 120U, "two scratch slots repack every layer every round");
    // Whole working set resident: one pack per matrix, then none.
    check(replay(30U * image, 30U, 4U, image, true) == 30U, "resident set packs each matrix once");
    // Budget for 10 of 30: the 10 stay (no churn), the other 20 repack per round as before, never more.
    const std::uint64_t partial = replay(10U * image, 30U, 4U, image, true);
    check(partial == 10U + 20U * 4U, "partial budget keeps admitted images and repacks only the rest");
    check(partial <= replay(0U, 30U, 4U, image, false), "never more repacks than the incumbent");
    // Prefill order (each matrix used several times back to back) keeps the scratch hit pattern.
    check(replay(0U, 1U, 8U, image, true) == 1U, "back-to-back uses of one matrix pack once");
}

void test_epoch_release() {
    PackResidencyBudget budget;
    budget.resolve_capacity(1U << 20U, 1U << 20U, 0U, 1U);
    ResidentPackTable<Key> table;
    int a = 0, b = 0;
    const Key ka{reinterpret_cast<std::uintptr_t>(&a), 512U, 2048U}, kb{reinterpret_cast<std::uintptr_t>(&b), 512U, 2048U};
    check(budget.admit(1000U) && budget.admit(2000U), "admit two images");
    table.add(ka, &a, 1000U, 3U);
    table.add(kb, &b, 2000U, 3U);
    check(table.find(ka, 3U) == &a && table.find(kb, 3U) == &b, "keys find their own image");
    check(table.find(ka, 4U) == nullptr, "an image of another epoch is never returned");
    check(!table.has_stale(3U) && table.has_stale(4U), "stale detection");
    const auto stale = table.take_stale(4U, budget);
    check(stale.size() == 2U && table.size() == 0U && budget.used() == 0U, "epoch change releases every image and its bytes");
    const Key kc{reinterpret_cast<std::uintptr_t>(&a), 512U, 4096U};
    check(!(kc == ka), "shape is part of the key");
}

void test_weight_address_reuse() {
    using strix::core::PackWeightRange;
    using strix::core::PackWeightRetirement;
    PackResidencyBudget budget;
    budget.resolve_capacity(1U << 20U, 1U << 20U, 0U, 1U);
    ResidentPackTable<Key> table;
    PackWeightRetirement retirement{&table, [](void* cache, PackWeightRange range) noexcept {
        static_cast<ResidentPackTable<Key>*>(cache)->retire_if([&](const Key& key) noexcept {
            return range.contains(reinterpret_cast<const void*>(key.weights));
        });
    }};

    std::optional<int> weights{7};
    const Key key{reinterpret_cast<std::uintptr_t>(&*weights), 512U, 2048U};
    const int live_weight = 13;
    const Key live_key{reinterpret_cast<std::uintptr_t>(&live_weight), 512U, 2048U};
    int old_image = *weights, live_image = live_weight, new_image = 0;
    const auto cache = [&](const Key& weight_key, int& image) {
        check(budget.admit(sizeof(image)), "admit a packed image");
        table.add(weight_key, &image, sizeof(image), 0U);
    };
    cache(key, old_image);
    cache(live_key, live_image);
    check(table.find(key, 0U) == &old_image, "original weights have a cached image");

    PackWeightRetirement::retire({key.weights, sizeof(*weights)});
    weights.reset();
    weights.emplace(29);
    const Key reloaded{reinterpret_cast<std::uintptr_t>(&*weights), key.width, key.outputs};
    check(reloaded == key, "different weights reused the same address and shape");
    check(table.find(reloaded, 0U) == nullptr, "the reused address misses the old image before reclaim");
    const auto stale = table.take_stale(0U, budget);
    check(stale.size() == 1U && stale.front().base == &old_image && budget.used() == sizeof(live_image),
        "only the retired weight image is reclaimed");

    new_image = *weights;
    cache(reloaded, new_image);
    const auto* hit = static_cast<const int*>(table.find(reloaded, 0U));
    check(hit && *hit == 29 && *hit != old_image, "reused address returns the freshly packed image");
    check(table.find(live_key, 0U) == &live_image, "unrelated live weights retain their image");
}

// The lane form's admission (include/strix/core/q8_lane_policy.hpp): 16-row decode windows take the VOPD form,
// 32-row and wider launches keep the lane form, the old shape rules stay, and STRIX_Q8_ROWS_LANE_MIN_ROWS=16
// restores the lane form at 16 rows.
void test_lane_admission() {
    namespace lane = strix::core::q8_lane;
    const auto admits = [](unsigned rows, std::uint32_t width, std::uint32_t outputs, unsigned min_rows = lane::kMinRows) {
        return lane::admits(true, rows, width, outputs, min_rows, lane::kMinOutputs);
    };
    check(!admits(16U, 2048U, 12288U), "16-row GDN input window takes the VOPD form");
    check(!admits(16U, 4096U, 2048U), "16-row GDN output window takes the VOPD form");
    check(admits(32U, 2048U, 12288U) && admits(64U, 2048U, 12288U), "32-row and wider launches keep the lane form");
    check(admits(16U, 2048U, 12288U, 16U), "MIN_ROWS=16 restores the lane form at 16 rows");
    check(!admits(64U, 2304U, 12288U) && !admits(64U, 2048U, 1280U), "width and output rules unchanged");
    check(!lane::admits(false, 64U, 2048U, 12288U, lane::kMinRows, lane::kMinOutputs), "STRIX_Q8_ROWS_LANE=0 disables the form");
}

// The lane cache's placement (src/hip_q8_rows_gemv.hpp lane_weights): take, else open a slab within the budget, else
// scratch. A fake allocator counts the device allocations one long prompt makes when it first meets every image.
struct Placement {
    PackResidencyBudget budget;
    strix::core::PackSlabArena arena;
    std::uintptr_t next = 1ULL << 40U;  // fake device addresses
    unsigned allocations = 0, scratch = 0;
    std::uintptr_t place(std::uint64_t bytes) {
        if (!budget.can_admit(bytes)) { ++scratch; return 0U; }
        std::uintptr_t at = arena.take(bytes);
        if (at == 0U) {
            if (const auto slab = arena.slab_for(bytes, budget.budget()); slab != 0U) {
                arena.add(next, slab);
                next += slab + 4096U;
                ++allocations;
                at = arena.take(bytes);
            }
        }
        if (at == 0U) { ++scratch; return 0U; }
        if (!budget.admit(bytes)) { arena.release(at, bytes); ++scratch; return 0U; }
        return at;
    }
};

void test_slab_arena() {
    using strix::core::PackSlabArena;
    constexpr std::uint64_t mib = 1ULL << 20U;
    // r0 of the DeepSeek pair: 433 MiB granted, ~1.2 MiB images: one allocation per slab instead of one per image.
    Placement p;
    p.budget.resolve_capacity(433U * mib * 16U, 433U * mib * 16U, 0U, PackResidencyBudget::kAuto);
    check(p.budget.budget() == 433U * mib, "grant = free / 16");
    const std::uint64_t image = 1200U * 1024U + 40U;  // not a multiple of the alignment
    std::vector<std::uintptr_t> at;
    for (int i = 0; i < 400; ++i) at.push_back(p.place(image));
    const auto admitted = static_cast<std::uint64_t>(std::count_if(at.begin(), at.end(), [](std::uintptr_t a) { return a != 0U; }));
    check(p.allocations == (433U + 63U) / 64U, "ceil(budget / 64 MiB) allocations, not one per image");
    check(p.arena.held() <= p.budget.budget(), "slabs never hold more than the budget");
    check(admitted + p.scratch == 400U && admitted >= 350U, "the budget's images are resident, the rest take scratch");
    check(p.budget.used() == admitted * image, "the budget counts image bytes as before");
    bool aligned = true, disjoint = true;
    for (std::size_t i = 0; i < at.size(); ++i) {
        if (at[i] == 0U) continue;
        aligned = aligned && at[i] % PackSlabArena::kAlign == 0U;
        if (i + 1U < at.size() && at[i + 1U] != 0U && at[i + 1U] > at[i])
            disjoint = disjoint && at[i + 1U] - at[i] >= image;
    }
    check(aligned && disjoint, "images are aligned and do not overlap");
    // An image larger than a slab gets a slab of its own size; past the unheld budget no slab opens.
    PackSlabArena big;
    check(big.slab_for(100U * mib, 433U * mib) == 100U * mib, "a large image opens a slab of its size");
    check(big.slab_for(10U * mib, 20U * mib) == 20U * mib, "a slab is capped by the unheld budget");
    big.add(1U << 20U, 20U * mib);
    check(big.slab_for(1U, 20U * mib) == 0U && big.take(21U * mib) == 0U, "no room and no budget: scratch path");
    // Release: a released range is reused at once (first fit), neighbours merge, a range at the top lowers the top,
    // and every slab rewinds once nothing is live.
    PackSlabArena r;
    r.add(4096U, 64U * mib);
    const auto a = r.take(mib), b = r.take(mib), c = r.take(mib);
    r.release(a, mib);
    check(r.take(mib) == a && r.live() == 3U * mib, "a partly released arena reuses the released range");
    r.release(a, mib);
    r.release(b, mib);
    check(r.take(2U * mib) == a, "adjacent released ranges merge");
    r.release(a, 2U * mib);
    r.release(c, mib);
    check(r.live() == 0U && r.take(mib) == a && r.held() == 64U * mib && r.slabs() == 1U, "all released: rewind, slab kept");
    const auto d = r.take(mib);
    r.release(d, mib);
    check(r.take(mib) == d, "a release at the top lowers the top");
    check(r.owns(a) && !r.owns(4096U + 64U * mib), "ownership covers the slab only");
    // Partial retire with a full budget (one 64 MiB slab, budget == held): retiring image A while B stays live returns
    // A's bytes with its budget, so the next image of A's size is resident again instead of taking scratch.
    Placement full;
    full.budget.resolve_capacity(64U * mib * 16U, 64U * mib * 16U, 0U, PackResidencyBudget::kAuto);
    check(full.budget.budget() == 64U * mib, "grant = one slab");
    const std::uint64_t half = 32U * mib;
    const auto ia = full.place(half), ib = full.place(half);
    check(ia != 0U && ib != 0U && full.allocations == 1U && full.arena.held() == full.budget.budget(), "slab full");
    check(full.place(half) == 0U && full.scratch == 1U, "a full budget takes scratch");
    full.budget.release(half);
    full.arena.release(ia, half);
    check(full.budget.can_admit(half) && full.arena.slab_for(half, full.budget.budget()) == 0U, "no new slab may open");
    check(full.place(half) == ia && full.allocations == 1U && full.scratch == 1U, "the retired range is resident again");
    // A take whose budget admit fails gives its range back: the top rewinds.
    PackSlabArena failed;
    failed.add(4096U, 64U * mib);
    const auto keep = failed.take(mib), lost = failed.take(mib);
    failed.release(lost, mib);
    check(failed.take(mib) == lost && keep == 4096U, "a failed admit returns its range");
}

} // namespace

// No capacity owner: the first image resolves the incumbent free-memory share (or the explicit request); an owner that
// deferred keeps first use from granting anything until its own resolve_capacity.
void test_first_use() {
    constexpr std::uint64_t mib = 1ULL << 20U;
    PackResidencyBudget unowned;
    check(!unowned.owner_managed() && !unowned.resolved(), "a fresh budget has no owner and no grant");
    unowned.resolve_first_use(1024U * mib, PackResidencyBudget::kAuto);
    check(unowned.resolved() && unowned.budget() == 64U * mib, "first use grants free / 16");
    check(unowned.admit(64U * mib) && !unowned.admit(1U), "the first-use grant bounds admission");
    unowned.resolve_first_use(4096U * mib, PackResidencyBudget::kAuto);
    check(unowned.budget() == 64U * mib, "first use resolves once");

    PackResidencyBudget requested;
    requested.resolve_first_use(1024U * mib, 8U);
    check(requested.budget() == 8U * mib, "an explicit request caps the first-use grant");
    PackResidencyBudget off;
    off.resolve_first_use(1024U * mib, 0U);
    check(off.resolved() && !off.admit(1U), "explicit 0 keeps first-use residency off");

    PackResidencyBudget owned;
    owned.defer_until_capacity();
    owned.resolve_first_use(1024U * mib, PackResidencyBudget::kAuto);
    check(owned.owner_managed() && !owned.resolved() && !owned.admit(1U), "a deferring owner blocks first-use grants");
    owned.resolve_capacity(1024U * mib, 1024U * mib, 0U, PackResidencyBudget::kAuto);
    check(owned.budget() == 64U * mib && owned.admit(64U * mib), "the owner's grant applies after its allocations");
}

int main() {
    test_budget_rule();
    test_capacity_plan();
    test_cyclic_schedule();
    test_epoch_release();
    test_weight_address_reuse();
    test_lane_admission();
    test_first_use();
    test_slab_arena();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("pack_residency_tests: PASS");
    return EXIT_SUCCESS;
}
