#pragma once
// Hybrid sink + recent BF16 / int8-middle page policy on the 64-token block-tiled paged KV pool
// (strix/session/paged_kv_pool.hpp): identity kv-int8-hybrid-s<sink_pages>-r<recent_pages>-v1 (identity(policy); the
// default policy is kv-int8-hybrid-s4-r4-v1), slot form fast_hybrid_int8.
//
// A slot of this form holds every logical page (64 positions) in one of two existing page layouts:
//   exact_bf16  (kv-bf16-block64-v1)  the sink pages [0, sink_pages) and every page at or past the demotion frontier
//   turbo_int8  (kv-int8-block64-v1)  the middle pages [sink_pages, demoted_end)
// The two layouts are the pool's own, unchanged: a BF16 page of a hybrid slot is byte for byte an exact_bf16 page and a
// middle page is byte for byte the turbo_int8 page of the same canonical rows. The index trailer is BF16 in both, so
// the pooled index keys never change precision. Pages of the two kinds have different sizes and live in two arenas
// (one PageFreeList each); the page table of a slot holds, per logical page, the physical page id inside the arena of
// that page's kind. The kind of a page is a function of two integers of the slot (page_kind()): no per-page tag.
//
// Policy (HybridPagePolicy, both counts are parameters of the form and travel with its identity; no model shape, device
// or memory size is assumed):
//   sink_pages    leading pages that never convert (default 4 = 256 positions)
//   recent_pages  trailing pages that stay BF16 (default 4 = the last 193 .. 256 positions), at least 1: the page that
//                 receives rows is always BF16
// With c committed positions the recent window is the pages [pages_for(c) - recent_pages, pages_for(c)).
//
// Demotion. Rows are always appended in BF16. A page becomes demotable when the *committed* length has moved the recent
// window past it: demote_pending() is [demoted_end, max(sink_pages, pages_for(committed) - recent_pages)). demote_next()
// maps an int8 page for the oldest pending page, hands the BF16 page back and returns the move; the backend runs the
// conversion (attn_core/paged_kv_hybrid.hpp: the kv-int8-tok-v1 row statements on the stored BF16 bits, trailer copied).
// Draft rows never demote anything: they extend the BF16 tail and are not part of the committed length.
//
// Rollback of rejected draft rows is truncate() to a length at or past the committed length: the length and the sealed
// block count go back, no page changes kind or owner, the page table and its epoch do not move, and every BF16 bit of
// the committed rows is as it was (a demoted page is always wholly below the committed window, so a rejected draft can
// never ask for one back).
//
// Rewind below the committed length (a shorter restored prefix) cannot give demoted rows their BF16 bits back. The rule:
//   - int8 pages that stay complete stay int8 (no second rounding); the frontier moves down to the new tail page;
//   - pages past the new end go back to their arenas when the rewind lands at or inside the demoted region;
//   - a partial tail page that is int8 is *promoted*: truncate() maps a BF16 page for it and returns the move, and the
//     backend rewrites its live rows as BF16 of the int8 reader value (code x scale, round to nearest even). New rows
//     then append to it in BF16. A caller that still has the canonical rows can instead rewind to the page boundary and
//     append them again.
// The promotion needs one BF16 page. It comes from the BF16 pages the same rewind returns (the pages at or past the
// old frontier) or from the free pages of the arena. Neither is guaranteed: a slot whose table ends at its frontier
// (after an earlier rewind to a page boundary inside the middle, or a rewind inside the window followed by trim())
// returns only int8 pages, and other slots may hold the rest of an oversubscribed BF16 arena. truncate() decides this
// before it writes anything and throws std::runtime_error with the slot, both arenas and the table epoch exactly as
// they were; promotion_blocked() is the same test without the throw. A pool provisioned at provision_pages() per slot
// never refuses.
//
// Budget. resident_pages() is the exact page split of a slot state; provision_pages() is the exact worst case of a
// slot (both arenas), given the largest number of rows a slot appends between two demotion passes (a prefill chunk or
// a draft window). Bytes are pages x the page bytes of the kind; every other byte count is an input.
//
// Host bookkeeping only, like the pool it sits on. All calls are externally serialized; a failed append, demotion or
// truncate changes nothing. The source page id of a move is free when the call returns: the backend runs the
// conversion before it stores into any page mapped after the call (stream order is enough). Pre-reservation of a whole
// context is not offered: it would map the context in BF16.
//
// This form changes bits (the middle pages are the int8 statement), so it is a FAST candidate under its own identity
// and needs its gate; nothing here enables it.
#include "strix/session/paged_kv_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAGED_KV_HYBRID_HD __host__ __device__
#else
#define STRIX_PAGED_KV_HYBRID_HD
#endif

namespace strix::session::paged_kv {

struct HybridPagePolicy {
    std::uint32_t sink_pages = 4U;    // leading pages kept in BF16
    std::uint32_t recent_pages = 4U;  // trailing pages kept in BF16 (>= 1)
};

[[nodiscard]] STRIX_PAGED_KV_HYBRID_HD constexpr bool valid(const HybridPagePolicy& policy) noexcept {
    return policy.recent_pages != 0U;
}
// Versioned identity of the form under `policy`: both counts change which pages hold int8 values, so two policies are
// two numerical policies and never share a cache or receipt key.
[[nodiscard]] inline std::string identity(const HybridPagePolicy& policy) {
    return "kv-int8-hybrid-s" + std::to_string(policy.sink_pages) + "-r" + std::to_string(policy.recent_pages) + "-v1";
}

// First page of the recent window of `committed` positions.
[[nodiscard]] STRIX_PAGED_KV_HYBRID_HD constexpr std::uint64_t recent_first_page(const HybridPagePolicy& policy,
    std::uint64_t committed) noexcept {
    const std::uint64_t pages = pages_for(committed);
    return pages > policy.recent_pages ? pages - policy.recent_pages : 0U;
}
// One past the last page that is int8 once every pending demotion of `committed` positions has run.
[[nodiscard]] STRIX_PAGED_KV_HYBRID_HD constexpr std::uint64_t demote_target(const HybridPagePolicy& policy,
    std::uint64_t committed) noexcept {
    const std::uint64_t first = recent_first_page(policy, committed);
    return first > policy.sink_pages ? first : policy.sink_pages;
}
// Layout kind of logical page `page` of a slot whose demotion frontier is `demoted_end` (>= sink_pages).
[[nodiscard]] STRIX_PAGED_KV_HYBRID_HD constexpr LayoutKind page_kind(std::uint32_t sink_pages, std::uint32_t demoted_end,
    std::uint32_t page) noexcept {
    return page >= sink_pages && page < demoted_end ? LayoutKind::turbo_int8 : LayoutKind::exact_bf16;
}

struct HybridLayout {
    HybridPagePolicy policy{};
    Layout bf16{};  // exact_bf16 pages: sink, recent window, uncommitted tail
    Layout int8{};  // turbo_int8 pages: the demoted middle

    [[nodiscard]] STRIX_PAGED_KV_HYBRID_HD constexpr const Layout& of(LayoutKind kind) const noexcept {
        return kind == LayoutKind::turbo_int8 ? int8 : bf16;
    }
};

[[nodiscard]] constexpr HybridLayout make_hybrid_layout(const HybridPagePolicy& policy, const Geometry& g) {
    if (!valid(policy)) throw std::invalid_argument("paged KV hybrid layout: the recent window needs at least one page");
    return {policy, make_layout(LayoutKind::exact_bf16, g), make_layout(LayoutKind::turbo_int8, g)};
}

// ---- page and byte accounting ---------------------------------------------------------------------------------------
struct HybridPages {
    std::uint64_t bf16 = 0, int8 = 0;
    [[nodiscard]] constexpr std::uint64_t total() const noexcept { return detail::saturating_add(bf16, int8); }
    friend constexpr bool operator==(const HybridPages&, const HybridPages&) = default;
};
[[nodiscard]] constexpr std::uint64_t bytes_of(const HybridLayout& layout, const HybridPages& pages) noexcept {
    return detail::saturating_add(detail::saturating_mul(pages.bf16, layout.bf16.page_bytes),
        detail::saturating_mul(pages.int8, layout.int8.page_bytes));
}
// Exact page split of a slot holding `committed` committed and `uncommitted` further positions (draft rows, or rows
// appended since the last demotion pass) once every pending demotion of the committed length has run.
[[nodiscard]] constexpr HybridPages resident_pages(const HybridPagePolicy& policy, std::uint64_t committed,
    std::uint64_t uncommitted = 0U) noexcept {
    const std::uint64_t total = pages_for(detail::saturating_add(committed, uncommitted));
    const std::uint64_t target = demote_target(policy, committed);  // <= pages_for(committed) <= total, or sink_pages
    const std::uint64_t int8 = target > policy.sink_pages ? target - policy.sink_pages : 0U;
    return {total - int8, int8};
}
// Exact worst case of one slot over its whole life up to `tokens` positions, when it appends at most `step_tokens`
// rows between two demotion passes: both arenas have to hold their own maximum (they are reached at different times).
//   BF16  sink + recent + pages_for(step_tokens), never more than the slot's pages
//   int8  the pages outside the sink and the recent window
[[nodiscard]] constexpr HybridPages provision_pages(const HybridPagePolicy& policy, std::uint64_t tokens,
    std::uint64_t step_tokens) noexcept {
    const std::uint64_t total = pages_for(tokens);
    const std::uint64_t kept = std::uint64_t{policy.sink_pages} + policy.recent_pages;
    const std::uint64_t bf16 = detail::saturating_add(kept, pages_for(step_tokens));
    return {bf16 < total ? bf16 : total, total > kept ? total - kept : 0U};
}

struct HybridBudgetInput {
    BudgetInput cohort{};           // device budget, the other resident bytes, slots, positions per slot
    std::uint64_t step_tokens = 0;  // most rows a slot appends between two demotion passes
};
struct HybridBudgetPlan {
    HybridPages pages{};                 // pages the cohort needs, per arena
    std::uint64_t pool_bytes = 0;        // both arenas
    std::uint64_t exact_pool_bytes = 0;  // the same cohort with every page in BF16
    std::uint64_t total_bytes = 0;
    bool admitted = false;
};
// Every product and sum saturates at 2^64 - 1 (plan_budget of the pool): no request wraps into an admitted plan.
[[nodiscard]] constexpr HybridBudgetPlan plan_hybrid_budget(const HybridLayout& layout,
    const HybridBudgetInput& in) noexcept {
    const auto slot = provision_pages(layout.policy, in.cohort.tokens_per_slot, in.step_tokens);
    HybridBudgetPlan plan;
    plan.pages = {detail::saturating_mul(in.cohort.slots, slot.bf16), detail::saturating_mul(in.cohort.slots, slot.int8)};
    plan.pool_bytes = bytes_of(layout, plan.pages);
    plan.exact_pool_bytes = detail::saturating_mul(
        detail::saturating_mul(in.cohort.slots, pages_for(in.cohort.tokens_per_slot)), layout.bf16.page_bytes);
    const auto other = detail::saturating_add(in.cohort.fixed_bytes,
        detail::saturating_mul(in.cohort.slots, in.cohort.per_slot_bytes));
    plan.total_bytes = detail::saturating_add(other, plan.pool_bytes);
    plan.admitted = plan.total_bytes <= in.cohort.device_budget_bytes;
    return plan;
}

// ---- the pool -------------------------------------------------------------------------------------------------------
struct PageRange {
    std::uint32_t first = 0, end = 0;  // logical pages [first, end)
    [[nodiscard]] constexpr std::uint32_t count() const noexcept { return end - first; }
};

// One page changing kind. `from_page` is an id of the arena the page leaves, `to_page` of the arena it enters.
struct PageMove {
    std::uint32_t logical_page = 0;
    std::uint32_t from_page = 0, to_page = 0;
    std::uint32_t live_tokens = 0;  // rows of the page the conversion reads: 64 for a demotion, 1 .. 63 for a promotion
};

struct HybridPoolConfig {
    HybridLayout layout{};
    std::uint32_t bf16_capacity_pages = 0;
    std::uint32_t int8_capacity_pages = 0;
    std::uint32_t slots = 1;
    std::uint32_t max_slot_tokens = 1U << 20;  // page table bound of one slot (as PoolConfig)
};

class HybridPagedKvPool {
public:
    explicit HybridPagedKvPool(const HybridPoolConfig& config)
        : config_(config), bf16_(config.bf16_capacity_pages), int8_(config.int8_capacity_pages), slots_(config.slots) {
        const auto& l = config.layout;
        if (!valid(l.policy) || !valid(l.bf16.geometry) || l.bf16.kind != LayoutKind::exact_bf16 ||
            l.int8.kind != LayoutKind::turbo_int8 || l.bf16.page_bytes == 0U || l.int8.page_bytes == 0U ||
            l.bf16.geometry.layers != l.int8.geometry.layers || l.bf16.geometry.kv_heads != l.int8.geometry.kv_heads ||
            l.bf16.geometry.head_dim != l.int8.geometry.head_dim ||
            l.bf16.geometry.index_elements != l.int8.geometry.index_elements)
            throw std::invalid_argument("paged KV hybrid pool: layout");
        if (config.slots == 0U) throw std::invalid_argument("paged KV hybrid pool: no slots");
    }

    [[nodiscard]] const HybridLayout& layout() const noexcept { return config_.layout; }
    [[nodiscard]] const HybridPagePolicy& policy() const noexcept { return config_.layout.policy; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return config_.slots; }

    // ---- slot lifecycle -------------------------------------------------------------------------------------------
    void open(std::uint32_t slot) {
        auto& s = at(slot);
        if (s.open) throw std::logic_error("paged KV hybrid pool: slot already open");
        const auto epoch = s.epoch + 1U;
        s = Slot{};
        s.open = true;
        s.epoch = epoch;
        s.demoted_end = policy().sink_pages;
    }
    [[nodiscard]] bool is_open(std::uint32_t slot) const { return at(slot).open; }

    // Append `count` positions (committed or draft rows); new pages are BF16. False, with nothing changed, when the
    // BF16 arena cannot supply the pages or the slot bound is exceeded.
    [[nodiscard]] bool append(std::uint32_t slot, std::uint32_t count) {
        auto& s = live(slot);
        const auto length = std::uint64_t{s.length} + count;
        if (length > config_.max_slot_tokens) return false;
        const auto want = static_cast<std::uint32_t>(pages_for(length));  // <= 2^26: max_slot_tokens is 32-bit
        if (want > s.table.size()) {
            const auto extra = want - static_cast<std::uint32_t>(s.table.size());
            if (extra > bf16_.free()) return false;
            s.table.reserve(want);
            for (std::uint32_t i = 0; i < extra; ++i) s.table.push_back(bf16_.acquire());
            ++s.epoch;
            bf16_peak_ = std::max(bf16_peak_, bf16_.used());
        }
        s.length = static_cast<std::uint32_t>(length);
        return true;
    }

    // The rows below `length` are verified output: they can no longer be rejected. The committed length only grows
    // here; a shorter prefix is truncate().
    void commit(std::uint32_t slot, std::uint32_t length) {
        auto& s = live(slot);
        if (length < s.committed || length > s.length) throw std::out_of_range("paged KV hybrid pool: commit range");
        s.committed = length;
    }
    [[nodiscard]] std::uint32_t committed(std::uint32_t slot) const { return live(slot).committed; }

    // Roll the slot back to `length` positions. At or past the committed length this is the rollback of rejected draft
    // rows: nothing but the length and the seal count changes. Below it, it is a rewind to a shorter prefix (header
    // comment); when that leaves a partial int8 tail page the page is promoted and the move is returned for the
    // backend to run before the next append. Throws std::out_of_range (length past the end) or std::runtime_error (no
    // BF16 page for the promotion, promotion_blocked()) before the first write: a throwing call changes nothing.
    std::optional<PageMove> truncate(std::uint32_t slot, std::uint32_t length) {
        auto& s = live(slot);
        const Rewind plan = plan_rewind(s, length);  // throws; nothing is written before this line returns
        if (!plan.promotes) {
            apply_rewind(s, length, plan);
            return std::nullopt;
        }
        // keep - 1 is a partial int8 page: it becomes the BF16 tail. Its BF16 page is secured before the slot changes:
        // a free page of the arena when there is one, else the first BF16 page this rewind returns (the page at the old
        // frontier; plan_rewind() refused the rewind that has neither).
        const std::uint32_t tail = plan.keep - 1U;
        std::uint32_t to_page = 0;
        std::uint32_t reused = kNoPage;  // logical page whose BF16 page is handed to the tail without leaving the arena
        if (bf16_.free() != 0U) {
            to_page = bf16_.acquire();
        } else {
            reused = s.demoted_end;
            to_page = s.table[reused];
        }
        const PageMove move{tail, s.table[tail], to_page, length & (kPageTokens - 1U)};
        apply_rewind(s, length, plan, reused);
        int8_.release(move.from_page);
        s.table[tail] = move.to_page;
        s.demoted_end = tail;
        return move;
    }
    // True when truncate(slot, length) would throw for want of a BF16 page: the rewind leaves a partial int8 tail
    // page, returns no BF16 page of its own and the BF16 arena has none free. Free a BF16 page (another slot's trim()
    // or close()) or rewind to the page boundary below instead. Throws std::out_of_range as truncate() does.
    [[nodiscard]] bool promotion_blocked(std::uint32_t slot, std::uint32_t length) const {
        const auto& s = live(slot);
        if (length > s.length) throw std::out_of_range("paged KV hybrid pool: truncate past the end");
        return rewind_of(s, length).blocked;
    }

    // Release the mapped pages past the last position (all BF16). Returns the number released.
    std::uint32_t trim(std::uint32_t slot) {
        auto& s = live(slot);
        const auto keep = static_cast<std::uint32_t>(pages_for(s.length));
        const auto released = static_cast<std::uint32_t>(s.table.size()) - keep;
        if (released == 0U) return 0U;
        for (auto i = s.table.size(); i > keep; --i) bf16_.release(s.table[i - 1U]);
        s.table.resize(keep);
        ++s.epoch;
        return released;
    }

    void close(std::uint32_t slot) {
        auto& s = live(slot);
        for (std::uint32_t page = 0; page < s.table.size(); ++page)
            (kind_of_page(s, page) == LayoutKind::turbo_int8 ? int8_ : bf16_).release(s.table[page]);
        const auto epoch = s.epoch + 1U;
        s = Slot{};
        s.epoch = epoch;
    }

    // ---- demotion -------------------------------------------------------------------------------------------------
    // Pages the committed length has moved out of the recent window and that are still BF16.
    [[nodiscard]] PageRange demote_pending(std::uint32_t slot) const {
        const auto& s = live(slot);
        const auto target = static_cast<std::uint32_t>(demote_target(policy(), s.committed));
        return {s.demoted_end, std::max(s.demoted_end, target)};
    }
    // Demote the oldest pending page: an int8 page is mapped for it and its BF16 page is handed back. No value, with
    // nothing changed, when nothing is pending or the int8 arena has no free page (demote_pending() tells them apart;
    // the page then simply stays BF16).
    std::optional<PageMove> demote_next(std::uint32_t slot) {
        if (demote_pending(slot).count() == 0U || int8_.free() == 0U) return std::nullopt;
        auto& s = live(slot);
        const std::uint32_t page = s.demoted_end;
        const PageMove move{page, s.table[page], int8_.acquire(), kPageTokens};
        bf16_.release(move.from_page);
        s.table[page] = move.to_page;
        ++s.demoted_end;
        ++s.epoch;
        int8_peak_ = std::max(int8_peak_, int8_.used());
        return move;
    }
    // The middle pages of the slot are [sink_pages, demoted_end(slot)).
    [[nodiscard]] std::uint32_t demoted_end(std::uint32_t slot) const { return live(slot).demoted_end; }

    // ---- pooled index sealing (as the pool: sequential, never an incomplete block) --------------------------------
    [[nodiscard]] BlockRange seal_pending(std::uint32_t slot) const {
        const auto& s = live(slot);
        return {s.sealed, s.length / kBlockTokens};
    }
    void seal(std::uint32_t slot, std::uint32_t end) {
        auto& s = live(slot);
        if (end < s.sealed || end > s.length / kBlockTokens) throw std::out_of_range("paged KV hybrid pool: seal range");
        s.sealed = end;
    }
    [[nodiscard]] std::uint32_t sealed_blocks(std::uint32_t slot) const { return live(slot).sealed; }
    [[nodiscard]] bool trailer_readable(std::uint32_t slot, std::uint32_t block) const { return block < live(slot).sealed; }
    [[nodiscard]] std::uint32_t unsealed_tokens(std::uint32_t slot) const {
        const auto& s = live(slot);
        return s.length - s.sealed * kBlockTokens;
    }

    // ---- addressing -----------------------------------------------------------------------------------------------
    [[nodiscard]] std::uint32_t length(std::uint32_t slot) const { return live(slot).length; }
    // Physical page of logical page i, an id of the arena of kind_of_page(slot, i).
    [[nodiscard]] std::span<const std::uint32_t> page_table(std::uint32_t slot) const { return live(slot).table; }
    // Changes whenever the slot's page table or a page kind changes (open, an append that maps pages, a demotion, a
    // rewind that releases or promotes, trim, close). A draft rollback does not change it.
    [[nodiscard]] std::uint64_t table_epoch(std::uint32_t slot) const { return at(slot).epoch; }
    [[nodiscard]] LayoutKind kind_of_page(std::uint32_t slot, std::uint32_t page) const {
        return kind_of_page(live(slot), page);
    }
    [[nodiscard]] LayoutKind kind_of(std::uint32_t slot, std::uint32_t position) const {
        return kind_of_page(live(slot), position >> kPageShift);
    }
    [[nodiscard]] std::uint32_t page_of(std::uint32_t slot, std::uint32_t position) const {
        const auto& s = live(slot);
        if ((position >> kPageShift) >= s.table.size())
            throw std::out_of_range("paged KV hybrid pool: position not mapped");
        return s.table[position >> kPageShift];
    }
    // True when the middle pages are one ascending run of the int8 arena (always for a solo session: demotions take
    // int8 ids in position order), so a reader of the middle hoists one base pointer.
    [[nodiscard]] bool middle_contiguous(std::uint32_t slot) const {
        const auto& s = live(slot);
        const auto sink = policy().sink_pages;
        for (std::uint32_t page = sink + 1U; page < s.demoted_end; ++page)
            if (s.table[page] != s.table[sink] + (page - sink)) return false;
        return true;
    }

    // ---- budget ---------------------------------------------------------------------------------------------------
    [[nodiscard]] HybridPages capacity_pages() const noexcept { return {bf16_.capacity(), int8_.capacity()}; }
    [[nodiscard]] HybridPages used_pages() const noexcept { return {bf16_.used(), int8_.used()}; }
    [[nodiscard]] HybridPages free_pages() const noexcept { return {bf16_.free(), int8_.free()}; }
    [[nodiscard]] HybridPages peak_pages() const noexcept { return {bf16_peak_, int8_peak_}; }
    [[nodiscard]] HybridPages committed_pages() const noexcept { return {bf16_.high_water(), int8_.high_water()}; }
    [[nodiscard]] HybridPages slot_pages(std::uint32_t slot) const {
        const auto& s = at(slot);
        if (!s.open) return {};
        const std::uint64_t int8 = s.demoted_end - policy().sink_pages;
        return {s.table.size() - int8, int8};
    }
    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept { return bytes_of(config_.layout, capacity_pages()); }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return bytes_of(config_.layout, used_pages()); }
    [[nodiscard]] std::uint64_t slot_bytes(std::uint32_t slot) const { return bytes_of(config_.layout, slot_pages(slot)); }

private:
    struct Slot {
        std::vector<std::uint32_t> table;
        std::uint64_t epoch = 0;
        std::uint32_t length = 0, committed = 0, sealed = 0;
        std::uint32_t demoted_end = 0;  // >= sink_pages; the int8 pages are [sink_pages, demoted_end)
        bool open = false;
    };
    [[nodiscard]] LayoutKind kind_of_page(const Slot& s, std::uint32_t page) const noexcept {
        return page_kind(policy().sink_pages, s.demoted_end, page);
    }
    // What truncate(length <= s.length) does to the pages of `s`; reads only.
    struct Rewind {
        std::uint32_t keep = 0;  // pages of the new length
        bool releases = false;   // the pages past `keep` go back to their arenas and the frontier moves
        bool promotes = false;   // page keep - 1 is a partial int8 page and becomes the BF16 tail
        bool blocked = false;    // promotes, and no BF16 page is or becomes available for it
    };
    static constexpr std::uint32_t kNoPage = 0xffffffffU;
    [[nodiscard]] Rewind rewind_of(const Slot& s, std::uint32_t length) const noexcept {
        Rewind plan;
        plan.keep = static_cast<std::uint32_t>(pages_for(length));
        if (length >= s.committed) return plan;  // draft rollback: no page changes
        const auto sink = policy().sink_pages;
        const bool partial = (length & (kPageTokens - 1U)) != 0U;
        plan.releases = s.demoted_end != sink && plan.keep <= s.demoted_end && (plan.keep != s.demoted_end || partial);
        plan.promotes = plan.releases && partial && plan.keep > sink;
        // With keep <= demoted_end the released pages [keep, table.size()) are int8 below the frontier and BF16 at or
        // past it: the rewind itself returns table.size() - demoted_end BF16 pages.
        plan.blocked = plan.promotes && s.table.size() == s.demoted_end && bf16_.free() == 0U;
        return plan;
    }
    [[nodiscard]] Rewind plan_rewind(const Slot& s, std::uint32_t length) const {
        if (length > s.length) throw std::out_of_range("paged KV hybrid pool: truncate past the end");
        const Rewind plan = rewind_of(s, length);
        if (plan.blocked) throw std::runtime_error("paged KV hybrid pool: no BF16 page to promote the rewind tail");
        return plan;
    }
    // The length, seal count, committed length and page release of truncate(); the promotion is the caller's. The
    // physical page of logical page `reused` (a BF16 page past the new end) stays live: the caller maps it to the tail.
    void apply_rewind(Slot& s, std::uint32_t length, const Rewind& plan, std::uint32_t reused = kNoPage) {
        s.length = length;
        s.sealed = std::min(s.sealed, length / kBlockTokens);
        if (length >= s.committed) return;
        s.committed = length;
        if (!plan.releases) return;
        // The rewind lands at or inside the demoted region: every page past the new end goes back to its arena.
        const auto sink = policy().sink_pages;
        for (auto page = static_cast<std::uint32_t>(s.table.size()); page > plan.keep; --page) {
            if (page - 1U == reused) continue;
            const bool middle = page_kind(sink, s.demoted_end, page - 1U) == LayoutKind::turbo_int8;
            (middle ? int8_ : bf16_).release(s.table[page - 1U]);
        }
        s.table.resize(plan.keep);
        s.demoted_end = std::max(sink, plan.keep);
        ++s.epoch;
    }
    [[nodiscard]] Slot& at(std::uint32_t slot) {
        if (slot >= slots_.size()) throw std::out_of_range("paged KV hybrid pool: slot");
        return slots_[slot];
    }
    [[nodiscard]] const Slot& at(std::uint32_t slot) const {
        if (slot >= slots_.size()) throw std::out_of_range("paged KV hybrid pool: slot");
        return slots_[slot];
    }
    [[nodiscard]] Slot& live(std::uint32_t slot) {
        auto& s = at(slot);
        if (!s.open) throw std::logic_error("paged KV hybrid pool: slot is not open");
        return s;
    }
    [[nodiscard]] const Slot& live(std::uint32_t slot) const {
        const auto& s = at(slot);
        if (!s.open) throw std::logic_error("paged KV hybrid pool: slot is not open");
        return s;
    }

    HybridPoolConfig config_;
    PageFreeList bf16_, int8_;
    std::vector<Slot> slots_;
    std::uint32_t bf16_peak_ = 0, int8_peak_ = 0;
};

}  // namespace strix::session::paged_kv

#undef STRIX_PAGED_KV_HYBRID_HD
