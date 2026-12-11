// Host tests for CohortExecutionArena (include/strix/session/cohort_arena.hpp).
#include "strix/session/cohort_arena.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

// Synthetic geometry and budget: stand-ins for what a model specification and the capacity
// planner supply. No value here describes a shipped model or machine.
constexpr std::uint64_t kTestBudgetBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kTestRowPadBytes = 128ULL;

strix::session::CohortModelArenaShape test_shape(std::uint32_t max_verify_rows = 64U,
                                                 std::uint32_t max_concurrency = 64U) {
    strix::session::CohortModelArenaShape shape;
    shape.hidden = 2048U;
    shape.hc_streams = 4U;
    shape.hc_rank = 256U;
    shape.hc_row_pad_bytes = kTestRowPadBytes;
    shape.gdn_qkv_width = 6144U;
    shape.gdn_z_width = 4096U;
    shape.gdn_value_heads = 32U;
    shape.gdn_head_dim = 128U;
    shape.qsa_q_heads = 16U;
    shape.qsa_kv_heads = 2U;
    shape.qsa_head_dim = 256U;
    shape.qsa_max_active_blocks = 2048U;
    shape.moe_experts = 256U;
    shape.moe_top_k = 8U;
    shape.moe_intermediate = 512U;
    shape.vocab_size = 250000U;
    shape.topk_entries = 1024U;
    shape.max_verify_rows = max_verify_rows;
    shape.max_concurrency = max_concurrency;
    shape.epoch_packet_bytes = 512ULL;
    shape.budget_bytes = kTestBudgetBytes;
    shape.alignment = 256U;
    return shape;
}

std::vector<std::uint32_t> lanes_upto(std::uint32_t n) {
    std::vector<std::uint32_t> lanes(n);
    for (std::uint32_t i = 0U; i < n; ++i) lanes[i] = i;
    return lanes;
}

void test_layout_alignment_and_invariance() {
    using namespace strix::session;

    const CohortExecutionArenaLayout layout_c1(make_cohort_arena_spec(test_shape(64U, 1U)));
    const CohortExecutionArenaLayout layout_c8(make_cohort_arena_spec(test_shape(64U, 8U)));
    const CohortExecutionArenaLayout layout_c64(make_cohort_arena_spec(test_shape(64U, 64U)));

    check(layout_c1.total_bytes() == layout_c8.total_bytes() &&
              layout_c8.total_bytes() == layout_c64.total_bytes(),
          "shared arena footprint does not depend on the slot count");
    // The size does follow the round width: the formulas read max_verify_rows, not max_concurrency.
    const CohortExecutionArenaLayout layout_r16(make_cohort_arena_spec(test_shape(16U, 64U)));
    const CohortExecutionArenaLayout layout_r32(make_cohort_arena_spec(test_shape(32U, 64U)));
    check(layout_r16.total_bytes() < layout_r32.total_bytes() &&
              layout_r32.total_bytes() < layout_c64.total_bytes(),
          "shared arena footprint grows with max_verify_rows");
    check(layout_r32.size(ArenaRegion::gdn_scratch) == 2ULL * layout_r16.size(ArenaRegion::gdn_scratch),
          "row-scaled region doubles with the round width");

    check(layout_c64.budget_bounded() && layout_c64.total_bytes() <= kTestBudgetBytes &&
              layout_c64.remaining_budget_bytes() == kTestBudgetBytes - layout_c64.total_bytes(),
          "arena fits the configured budget and reports the remainder");
    check(layout_c64.total_bytes() > 0ULL && (layout_c64.total_bytes() % layout_c64.alignment()) == 0ULL,
          "total arena size is non-zero and aligned");
    check(layout_c64.used_bytes() <= layout_c64.total_bytes(),
          "used_bytes <= total_bytes with alignment accounting");

    // Every present region is non-overlapping, in ascending offset order, and aligned.
    constexpr std::array<ArenaRegion, 6> regions{
        ArenaRegion::hc_streams, ArenaRegion::gdn_scratch, ArenaRegion::qsa_scratch,
        ArenaRegion::moe_scratch, ArenaRegion::head_logits_topk, ArenaRegion::epoch_packets,
    };
    std::uint64_t prev_end = 0ULL;
    for (const auto r : regions) {
        check(layout_c64.present(r), "all primary arena regions are present");
        const auto off = layout_c64.offset(r);
        const auto sz = layout_c64.size(r);
        const auto aligned_sz = layout_c64.slice(r).aligned_size;
        const auto align = layout_c64.region_alignment(r);
        check(off >= prev_end, "regions do not overlap (including aligned spans)");
        check((off % align) == 0ULL && (off % kCohortMinAlign) == 0ULL,
              "region offset satisfies >= 128B alignment");
        check(align >= layout_c64.alignment() && align >= kCohortMinAlign,
              "effective region alignment >= arena alignment and >= 128B");
        check(aligned_sz >= sz && (aligned_sz % align) == 0ULL,
              "aligned span covers region size and is aligned");
        prev_end = off + aligned_sz;
    }
    check(!layout_c64.present(ArenaRegion::extra), "optional extra region is absent by default");
    expect_throws([&] { (void)layout_c64.offset(ArenaRegion::extra); }, "reading absent region throws");

    // The stream region carries the declared row pad, and the top-k scratch the declared entries.
    const auto expected_hc = 64ULL * ((4ULL * 2048ULL * 2ULL + kTestRowPadBytes) * 2ULL + 256ULL * 4ULL);
    check(layout_c64.size(ArenaRegion::hc_streams) == expected_hc, "stream region includes the declared row pad");
    check(layout_c64.size(ArenaRegion::head_logits_topk) == 64ULL * (250000ULL + 1024ULL) * 4ULL,
          "head region is rows x (vocab + declared top-k entries)");

    // Nothing is assumed for an undeclared shape.
    expect_throws([] { (void)make_cohort_arena_spec(CohortModelArenaShape{}); }, "undeclared shape rejected");
    auto no_budget = test_shape();
    no_budget.budget_bytes = 0ULL;
    expect_throws([&] { (void)make_cohort_arena_spec(no_budget); }, "shape without a budget rejected");
}

void test_custom_alignment_and_budget_guards() {
    using namespace strix::session;

    CohortArenaSpec custom;
    custom.max_verify_rows = 64U;
    custom.max_concurrency = 64U;
    custom.alignment = 256U;
    custom.budget_bytes = 4096ULL;
    custom.region(ArenaRegion::hc_streams) = {512ULL, 512U};
    custom.region(ArenaRegion::epoch_packets) = {1024ULL, 128U};

    const CohortExecutionArenaLayout layout(custom);
    check(layout.offset(ArenaRegion::hc_streams) == 0ULL, "first region starts at 0");
    check(layout.region_alignment(ArenaRegion::hc_streams) == 512U, "region can request stricter alignment");
    check(layout.alignment() == 256U && layout.base_alignment() == 512U,
          "base alignment is the strictest present region alignment");
    check(layout.offset(ArenaRegion::epoch_packets) == 512ULL, "second region respects arena alignment");
    check(layout.total_bytes() == 1536ULL && layout.remaining_budget_bytes() == 4096ULL - 1536ULL,
          "remaining budget accounting");

    // Mixed alignment non-overlap: region with stricter alignment reserves full aligned span.
    CohortArenaSpec mixed;
    mixed.max_verify_rows = 8U;
    mixed.max_concurrency = 4U;
    mixed.alignment = 128U;
    mixed.budget_bytes = 4096ULL;
    mixed.region(ArenaRegion::hc_streams) = {100ULL, 512U};
    mixed.region(ArenaRegion::epoch_packets) = {128ULL, 128U};
    const CohortExecutionArenaLayout mixed_layout(mixed);
    check(mixed_layout.offset(ArenaRegion::hc_streams) == 0ULL &&
              mixed_layout.slice(ArenaRegion::hc_streams).aligned_size == 512ULL &&
              mixed_layout.offset(ArenaRegion::epoch_packets) == 512ULL &&
              mixed_layout.total_bytes() == 640ULL && mixed_layout.base_alignment() == 512U,
          "mixed-alignment regions keep disjoint aligned spans");

    // An absent region's alignment request does not raise the base requirement.
    CohortArenaSpec absent = mixed;
    absent.region(ArenaRegion::hc_streams) = {0ULL, 4096U};
    check(CohortExecutionArenaLayout(absent).base_alignment() == 128U,
          "absent region does not constrain the base address");

    // Budget: exceeding it throws; an undeclared (zero) budget throws; unbounded is explicit.
    custom.budget_bytes = 1024ULL;
    expect_throws([&] { (void)CohortExecutionArenaLayout(custom); }, "exceeding budget_bytes rejected");
    custom.budget_bytes = 1536ULL;
    check(CohortExecutionArenaLayout(custom).remaining_budget_bytes() == 0ULL, "exact-fit budget admitted");
    custom.budget_bytes = 0ULL;
    expect_throws([&] { (void)CohortExecutionArenaLayout(custom); }, "undeclared budget rejected, never unlimited");
    expect_throws([] { (void)CohortExecutionArenaLayout(CohortArenaSpec{}); }, "default spec rejected");
    custom.budget_bytes = kCohortBudgetUnbounded;
    check(!CohortExecutionArenaLayout(custom).budget_bounded(), "explicit unbounded budget admitted");

    // Invalid alignments / row bounds / overflow rejected.
    CohortArenaSpec bad = custom;
    bad.alignment = 300U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "non-power-of-two alignment rejected");

    bad = custom;
    bad.alignment = 64U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "alignment < 128 rejected");

    bad = custom;
    bad.region(ArenaRegion::epoch_packets) = {256ULL, 64U};
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "region alignment < 128 rejected");

    // A model without recurrence or routed experts omits those regions.
    auto dense = test_shape();
    dense.gdn_qkv_width = 0U;
    dense.gdn_z_width = 0U;
    dense.gdn_value_heads = 0U;
    dense.moe_experts = 0U;
    dense.moe_top_k = 0U;
    const CohortExecutionArenaLayout dense_layout(make_cohort_arena_spec(dense));
    check(!dense_layout.present(ArenaRegion::gdn_scratch) && !dense_layout.present(ArenaRegion::moe_scratch),
          "dense model omits recurrence and routed-expert scratch regions");

    bad = custom;
    bad.max_verify_rows = 65U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "max_verify_rows > 64 rejected");

    bad = custom;
    bad.max_concurrency = 65U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "max_concurrency > 64 rejected");

    bad = custom;
    bad.region(ArenaRegion::gdn_scratch) = {std::numeric_limits<std::uint64_t>::max(), 256U};
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "alignment overflow rejected");
}

void test_memory_decoupling_accounting() {
    using namespace strix::session;

    const CohortExecutionArenaLayout layout(make_cohort_arena_spec(test_shape()));
    const PersistentSlotStateSpec slot_spec{1000ULL, 200ULL, 30ULL, 4ULL, 0ULL};
    const std::uint64_t persistent_per_slot = slot_spec.total_bytes();
    check(persistent_per_slot == 1234ULL, "persistent per-slot state sums its parts");
    constexpr std::uint64_t kProvisionalBank = 500ULL;
    const CohortMemoryBudget budget{layout.total_bytes(), persistent_per_slot, kProvisionalBank};

    // Coupled reference: the same round scratch charged once per slot (caller-supplied figure).
    const std::uint64_t coupled_per_slot = layout.total_bytes();
    for (const std::uint32_t slots : {1U, 8U, 32U, 64U}) {
        const auto decoupled = budget.total_bytes(slots, slots);
        const auto coupled = budget.coupled_bytes(slots, coupled_per_slot);
        const auto saved = budget.saved_bytes(slots, slots, coupled_per_slot);
        check(decoupled == layout.total_bytes() + slots * (persistent_per_slot + kProvisionalBank),
              "decoupled total = one arena + per-slot state + per-lane bank");
        check(coupled == slots * (persistent_per_slot + coupled_per_slot), "coupled total charges scratch per slot");
        check(saved == (coupled > decoupled ? coupled - decoupled : 0ULL), "saved bytes never underflow");
    }
    check(budget.saved_bytes(1U, 1U, coupled_per_slot) == 0ULL, "one slot saves nothing");
    check(budget.saved_bytes(32U, 32U, coupled_per_slot) == 31ULL * layout.total_bytes() - 32ULL * kProvisionalBank,
          "32 slots save 31 arenas less the provisional banks");
    expect_throws([&] { (void)budget.coupled_bytes(2U, std::numeric_limits<std::uint64_t>::max()); },
                  "coupled accounting overflow rejected");
}

void test_base_alignment_enforced() {
    using namespace strix::session;

    CohortArenaSpec spec;
    spec.max_verify_rows = 64U;
    spec.max_concurrency = 64U;
    spec.alignment = 256U;
    spec.budget_bytes = 8192ULL;
    spec.region(ArenaRegion::hc_streams) = {512ULL, 512U};
    spec.region(ArenaRegion::epoch_packets) = {1024ULL, 128U};
    const CohortExecutionArenaLayout layout(spec);
    const auto ok = [] { return true; };

    // 0x100100 is aligned to the arena's 256 bytes but not to the 512-byte region: every offset
    // would be 512-aligned and no address would be.
    expect_throws([&] { CohortExecutionArena(layout, 0x100100ULL, ok); },
                  "base aligned to the arena but not to the strictest region rejected");
    expect_throws([&] { CohortExecutionArena(layout, 0x100080ULL, ok); }, "128B-only base rejected for 512B region");
    expect_throws([&] { CohortExecutionArena(layout, 0x100040ULL, ok); }, "base below 128B alignment rejected");
    expect_throws([&] { CohortExecutionArena(layout, 0x1004ULL, ok); }, "unaligned base address rejected");

    CohortExecutionArena arena(layout, 0x100200ULL, ok);
    const std::array<std::uint32_t, 1> lane{0U};
    auto lease = arena.try_acquire(lane, 1U);
    check(lease.has_value(), "512-aligned base admitted");
    for (const auto r : {ArenaRegion::hc_streams, ArenaRegion::epoch_packets}) {
        const auto address = lease->region_address(r);
        check((address % layout.region_alignment(r)) == 0U && (address % kCohortMinAlign) == 0U,
              "every region address satisfies its own alignment and >= 128B");
    }
    check(lease->region_ptr<std::uint8_t>(ArenaRegion::hc_streams) ==
              reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(0x100200ULL)),
          "region_ptr is the region address");
    lease->complete();

    // Minimum: a 128-byte arena accepts a 128-aligned base and nothing looser.
    CohortArenaSpec small = spec;
    small.alignment = 128U;
    small.region(ArenaRegion::hc_streams) = {512ULL, 0U};
    const CohortExecutionArenaLayout small_layout(small);
    check(small_layout.base_alignment() == 128U, "128B arena needs a 128B base");
    expect_throws([&] { CohortExecutionArena(small_layout, 0x100040ULL, ok); }, "64B-aligned base rejected");
    (void)CohortExecutionArena(small_layout, 0x100080ULL, ok);

    // A default (empty) layout is not a usable arena.
    expect_throws([&] { CohortExecutionArena(CohortExecutionArenaLayout{}, 0U, ok); }, "empty layout rejected");

    // Layout-only arena (base 0): leases work for accounting, addresses are refused.
    CohortExecutionArena accounting(layout, 0U, ok);
    auto dry = accounting.try_acquire(lane, 1U);
    check(dry.has_value(), "layout-only arena leases");
    expect_throws([&] { (void)dry->region_address(ArenaRegion::hc_streams); }, "layout-only arena has no address");
    expect_throws([&] { (void)dry->region_ptr<float>(ArenaRegion::epoch_packets); },
                  "layout-only arena has no pointer");
    dry->complete();
}

void test_round_lease_and_fence_lifecycle() {
    using namespace strix::session;

    CohortArenaSpec spec;
    spec.max_verify_rows = 64U;
    spec.max_concurrency = 64U;
    spec.alignment = 256U;
    spec.budget_bytes = 8192ULL;
    spec.region(ArenaRegion::hc_streams) = {4096ULL, 256U};
    spec.region(ArenaRegion::epoch_packets) = {1024ULL, 128U};

    const CohortExecutionArenaLayout layout(spec);

    expect_throws([&] { CohortExecutionArena(layout, 0x10000ULL, nullptr); }, "null fence rejected");

    bool fence_ready = false;
    CohortExecutionArena arena(layout, 0x100000ULL, [&] { return fence_ready; });
    check(arena.available(), "fresh arena is available");

    // Out-of-bounds round requests are refused without modifying phase.
    const auto one = lanes_upto(1U);
    check(!arena.try_acquire(one, 0U).has_value(), "zero round_rows rejected");
    check(!arena.try_acquire(one, 65U).has_value(), "round_rows > 64 rejected");
    check(!arena.try_acquire(lanes_upto(0U), 1U).has_value(), "empty lane set rejected");
    check(!arena.try_acquire(lanes_upto(65U), 1U).has_value(), "more lanes than max_concurrency rejected");
    check(!arena.try_acquire(std::array<std::uint32_t, 1>{64U}, 1U).has_value(), "lane id out of range rejected");
    check(arena.available(), "failed try_acquire leaves arena idle");

    // Acquire and complete explicitly.
    {
        auto lease = arena.try_acquire(lanes_upto(8U), 24U);
        check(lease.has_value(), "valid acquire succeeds");
        check(!arena.available(), "borrowed arena is not available");
        check(!arena.try_acquire(lanes_upto(4U), 16U).has_value(), "concurrent acquire refused");
        check(lease->round_id() == 1ULL && lease->active_rows() == 24U && lease->active_lanes() == 8U,
              "lease records round metadata");
        check(lease->region_address(ArenaRegion::hc_streams) == 0x100000ULL,
              "first region pointer matches aligned base");
        check(lease->region_address(ArenaRegion::epoch_packets) == 0x101000ULL,
              "second region pointer matches aligned offset");
        lease->complete();
        expect_throws([&] { (void)lease->region_address(ArenaRegion::hc_streams); }, "completed lease is expired");
    }
    check(arena.available(), "completed lease returns arena to idle immediately");

    // Uncompleted lease arms fence until fence_ready flips true; its lanes stay pinned meanwhile.
    {
        const std::array<std::uint32_t, 2> pinned{3U, 5U};
        auto lease = arena.try_acquire(pinned, 64U);
        check(lease.has_value(), "64-row acquire succeeds");
        auto moved = std::move(*lease);
        check(moved.active_rows() == 64U && moved.active_lanes() == 2U, "moved lease keeps its round");
    }
    check(!arena.available(), "uncompleted lease leaves fence armed");
    check(!arena.can_retire(3U) && !arena.can_retire(5U) && arena.can_retire(4U),
          "lanes of a fenced round cannot retire; untouched lanes can");
    check(!arena.try_acquire(lanes_upto(4U), 8U).has_value(), "cannot acquire while fenced");
    fence_ready = true;
    check(arena.available() && arena.can_retire(3U), "fence completion releases arena and lanes");
    auto next = arena.try_acquire(lanes_upto(64U), 16U);
    check(next.has_value() && next->round_id() == 3ULL, "re-acquire succeeds after fence");
    next->complete();
    check(arena.rounds_executed() == 3ULL && arena.peak_round_rows() == 64U && arena.peak_active_lanes() == 64U,
          "arena telemetry tracks rounds and peaks");
}

// One byte range backing both a prefill arena and the cohort arena: each owner's availability
// gates the other, so the two leases never overlap and each fence is honoured.
void test_shared_storage_with_prefill_arena() {
    using namespace strix::session;

    CohortArenaSpec spec;
    spec.max_verify_rows = 16U;
    spec.max_concurrency = 4U;
    spec.alignment = 128U;
    spec.budget_bytes = 4096ULL;
    spec.region(ArenaRegion::extra) = {2048ULL, 0U};
    const CohortExecutionArenaLayout layout(spec);

    bool prefill_done = false;
    bool round_done = false;
    PrefillArena prefill(512U, 4U, [&] { return prefill_done; });
    CohortExecutionArena cohort(layout, 0x200000ULL, [&] { return round_done; },
                                [&] { return prefill.available(); });
    const std::array<std::uint32_t, 2> lanes{0U, 1U};

    // Prefill borrows first: the round declines while it is borrowed and while it is fenced.
    {
        auto p = prefill.try_acquire(lanes, 256U);
        check(p.has_value(), "prefill borrows the shared storage");
        check(!cohort.try_acquire(lanes, 8U).has_value(), "round declines while prefill is borrowed");
    }
    check(!cohort.try_acquire(lanes, 8U).has_value(), "round declines while prefill is fenced");
    check(cohort.available() && cohort.rounds_executed() == 0ULL, "declined round leaves the cohort arena idle");
    prefill_done = true;

    // Round borrows next: the prefill owner consults the cohort arena before it borrows.
    {
        auto r = cohort.try_acquire(lanes, 8U);
        check(r.has_value(), "round borrows after the prefill fence");
        check(!cohort.available(), "prefill owner sees the round in flight");
    }
    check(!cohort.available(), "prefill owner sees the round fence");
    round_done = true;
    check(cohort.available() && prefill.available(), "both owners idle after both fences");
    auto p = prefill.try_acquire(lanes, 512U);
    check(p.has_value(), "prefill borrows again once the round fence passed");
    p->complete();

    // Disjoint storage (no co-owner): the two arenas are independent.
    bool other_done = false;
    PrefillArena other(512U, 4U, [&] { return other_done; });
    CohortExecutionArena independent(layout, 0x300000ULL, [] { return true; });
    auto held = other.try_acquire(lanes, 1U);
    auto round = independent.try_acquire(lanes, 1U);
    check(held.has_value() && round.has_value(), "disjoint storage: prefill and round leases coexist");
    held->complete();
    round->complete();
}

}  // namespace

int main() {
    test_layout_alignment_and_invariance();
    test_custom_alignment_and_budget_guards();
    test_memory_decoupling_accounting();
    test_base_alignment_enforced();
    test_round_lease_and_fence_lifecycle();
    test_shared_storage_with_prefill_arena();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("cohort arena: PASS");
    return EXIT_SUCCESS;
}
