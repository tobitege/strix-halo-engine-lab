#pragma once
// Shared round execution scratch arena (CohortExecutionArena) and memory-decoupling accounting.
//
// One arena per engine holds the transient forward / verify round scratch (hyper-connection stream
// buffers, recurrence scratch, attention query / score / union buffers, routed-expert scratch, the
// head logits / top-k buffer and the double-buffered round packet). Its size depends on the widest
// verify round, never on the number of concurrent slots. Per-slot memory keeps only persistent
// state (recurrent matrix, convolution history, lookup ring, page table, optional drafter ring).
//
// Nothing here is compiled in for one model or one machine. The engine supplies
//   - the geometry (CohortModelArenaShape, from the model specification), and
//   - the byte budget (CohortArenaSpec::budget_bytes, from the capacity planner / configuration).
// A spec without a declared budget is rejected; kCohortBudgetUnbounded is the explicit opt-out.
//
// Relation to the other arenas
//   - strix::exec::Arena / ExecutionArenaPlan place step buffers by launch lifetime inside one
//     alignment. Every region of this arena is live for the whole round, so no lifetime aliasing
//     applies between regions; a region's owner may still sub-plan it with exec::Arena.
//   - strix::session::PrefillArena is the lease / fence gate for row-scaled scratch. This class
//     does not re-implement that gate: it owns one PrefillArena (capacity = max_verify_rows,
//     lanes = max_concurrency) and adds only the byte layout and the base address.
//
// Integration contract with an existing prefill arena
//   1. Disjoint storage (the default): the cohort arena and the prefill arena each get their own
//      byte range from the capacity planner, each with its own fence. Nothing else is required.
//   2. Shared storage: when one byte range backs both, pass the prefill arena's availability as
//      `co_owner_free` (see the constructor). try_acquire() then declines while the prefill lease
//      is borrowed or fenced, and the prefill owner must consult CohortExecutionArena::available()
//      before its own try_acquire, as prefill_arena.hpp requires of "any other user of the same
//      storage". Both fences must cover every access submitted to the shared range.
//   3. Lane retirement: can_retire(lane) answers for the lanes pinned by the current round, with
//      the same meaning as PrefillArena::can_retire.
//   4. The base address must satisfy base_alignment(): the strictest region alignment, never
//      below 128 bytes. A layout-only arena (base 0) hands out offsets but no addresses.
//
// Backend-neutral and host-testable: power-of-two alignment, overflow-checked byte layout,
// budget accounting, and round-lease / fence gating through PrefillArena.

#include "strix/session/prefill_arena.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace strix::session {

enum class ArenaRegion : std::uint8_t {
    hc_streams = 0,     // padded hyper-connection stream buffers
    gdn_scratch,        // recurrence QKVZ / core transient scratch
    qsa_scratch,        // attention query / score / block-union transient buffers
    moe_scratch,        // routed-expert codes / accumulators / union CSR tables
    head_logits_topk,   // LM-head logits and top-k scratch for the widest round
    epoch_packets,      // double-buffered round packet
    extra,              // optional engine-declared transient round scratch
};

inline constexpr std::size_t kArenaRegions = 7U;
// Structural limits of the round table (rows and lanes one round can name), not memory sizes.
inline constexpr std::uint32_t kCohortMaxConcurrency = 64U;
inline constexpr std::uint32_t kCohortMaxVerifyRows = 64U;
// Smallest alignment any region or the base address may have.
inline constexpr std::size_t kCohortMinAlign = 128U;
// Explicit "no byte limit" value for CohortArenaSpec::budget_bytes. Zero is "not declared".
inline constexpr std::uint64_t kCohortBudgetUnbounded = std::numeric_limits<std::uint64_t>::max();

struct ArenaRegionSpec {
    std::uint64_t bytes = 0ULL;
    std::size_t align = 0U;  // 0 = inherit arena alignment; otherwise a power of two >= 128 (raised to the arena's)
};

// Engine-supplied transient scratch specification (fixed for the engine, independent of C).
// alignment and budget_bytes have no default: the engine declares both.
struct CohortArenaSpec {
    std::uint32_t max_verify_rows = 0U;
    std::uint32_t max_concurrency = 0U;
    std::size_t alignment = 0U;
    std::uint64_t budget_bytes = 0ULL;  // from configuration / the capacity planner; 0 is rejected
    std::array<ArenaRegionSpec, kArenaRegions> regions{};

    [[nodiscard]] ArenaRegionSpec& region(ArenaRegion r) {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena: invalid ArenaRegion");
        return regions[idx];
    }
    [[nodiscard]] const ArenaRegionSpec& region(ArenaRegion r) const {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena: invalid ArenaRegion");
        return regions[idx];
    }
};

// Model geometry for the transient round-scratch sizes. Every field comes from the model
// specification (or the exec arena plan); a zero width leaves its region out. No model is the default.
struct CohortModelArenaShape {
    std::uint32_t hidden = 0U;
    std::uint32_t hc_streams = 0U;
    std::uint32_t hc_rank = 0U;
    std::uint64_t hc_row_pad_bytes = 0ULL;  // row pitch padding of the stream buffers (core row layout policy)
    std::uint32_t gdn_qkv_width = 0U;
    std::uint32_t gdn_z_width = 0U;
    std::uint32_t gdn_value_heads = 0U;
    std::uint32_t gdn_head_dim = 0U;
    std::uint32_t qsa_q_heads = 0U;
    std::uint32_t qsa_kv_heads = 0U;
    std::uint32_t qsa_head_dim = 0U;
    std::uint32_t qsa_max_active_blocks = 0U;
    std::uint32_t moe_experts = 0U;
    std::uint32_t moe_top_k = 0U;
    std::uint32_t moe_intermediate = 0U;
    std::uint32_t vocab_size = 0U;
    std::uint32_t topk_entries = 0U;  // per-row top-k scratch entries beside the logits
    std::uint32_t max_verify_rows = 0U;
    std::uint32_t max_concurrency = 0U;
    std::uint64_t epoch_packet_bytes = 0ULL;
    std::uint64_t budget_bytes = 0ULL;
    std::size_t alignment = 0U;
};

namespace detail {

[[nodiscard]] constexpr bool is_power_of_two(std::size_t v) noexcept { return v != 0U && std::has_single_bit(v); }

[[nodiscard]] inline std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b) {
    if (a != 0ULL && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::length_error("cohort arena: size multiplication overflow");
    return a * b;
}

[[nodiscard]] inline std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::length_error("cohort arena: size addition overflow");
    return a + b;
}

[[nodiscard]] inline std::uint64_t align_up_u64(std::uint64_t value, std::size_t align) {
    if (!is_power_of_two(align)) throw std::invalid_argument("cohort arena: alignment must be a power of two");
    const std::uint64_t mask = static_cast<std::uint64_t>(align) - 1ULL;
    return checked_add_u64(value, mask) & ~mask;
}

}  // namespace detail

// Builds a CohortArenaSpec from model geometry: sized by max_verify_rows, independent of C.
[[nodiscard]] inline CohortArenaSpec make_cohort_arena_spec(const CohortModelArenaShape& shape) {
    if (shape.hidden == 0U || shape.hc_streams == 0U || shape.max_verify_rows == 0U ||
        shape.max_verify_rows > kCohortMaxVerifyRows || shape.max_concurrency == 0U ||
        shape.max_concurrency > kCohortMaxConcurrency || shape.vocab_size == 0U ||
        !detail::is_power_of_two(shape.alignment) || shape.alignment < kCohortMinAlign)
        throw std::invalid_argument("cohort arena: invalid model shape or alignment");
    if (shape.budget_bytes == 0ULL)
        throw std::invalid_argument("cohort arena: budget_bytes is not declared");

    const std::uint64_t rows = shape.max_verify_rows;
    const std::uint64_t row_hidden_bytes = detail::checked_mul_u64(shape.hidden, sizeof(std::uint16_t));
    const std::uint64_t hc_stream_stride =
        detail::checked_add_u64(detail::checked_mul_u64(shape.hc_streams, row_hidden_bytes), shape.hc_row_pad_bytes);
    const std::uint64_t hc_streams_bytes = detail::checked_add_u64(
        detail::checked_mul_u64(rows, detail::checked_mul_u64(hc_stream_stride, 2ULL)),
        detail::checked_mul_u64(rows, detail::checked_mul_u64(shape.hc_rank, sizeof(float))));

    const std::uint64_t gdn_width = detail::checked_add_u64(shape.gdn_qkv_width, shape.gdn_z_width);
    const std::uint64_t gdn_core =
        detail::checked_mul_u64(shape.gdn_value_heads, detail::checked_mul_u64(shape.gdn_head_dim, sizeof(float)));
    const std::uint64_t gdn_scratch_bytes = detail::checked_mul_u64(
        rows, detail::checked_add_u64(detail::checked_mul_u64(gdn_width, sizeof(float)), gdn_core));

    const std::uint64_t qsa_q_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_q_heads, detail::checked_mul_u64(shape.qsa_head_dim, sizeof(float))));
    const std::uint64_t qsa_scores_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_q_heads,
                                      detail::checked_mul_u64(shape.qsa_max_active_blocks, sizeof(float))));
    const std::uint64_t qsa_union_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_max_active_blocks, sizeof(std::uint32_t)));
    const std::uint64_t qsa_scratch_bytes =
        detail::checked_add_u64(qsa_q_bytes, detail::checked_add_u64(qsa_scores_bytes, qsa_union_bytes));

    std::uint64_t moe_scratch_bytes = 0ULL;
    if (shape.moe_experts != 0U && shape.moe_top_k != 0U) {
        const std::uint64_t moe_a8_codes = detail::checked_mul_u64(rows, shape.hidden);
        const std::uint64_t moe_routed_slots = detail::checked_mul_u64(rows, shape.moe_top_k);
        const std::uint64_t moe_accum = detail::checked_mul_u64(
            moe_routed_slots, detail::checked_mul_u64(shape.moe_intermediate, sizeof(float) * 2ULL));
        const std::uint64_t moe_csr = detail::checked_mul_u64(
            detail::checked_add_u64(shape.moe_experts, moe_routed_slots), sizeof(std::uint32_t) * 4ULL);
        moe_scratch_bytes =
            detail::checked_add_u64(moe_a8_codes, detail::checked_add_u64(moe_accum, moe_csr));
    }

    const std::uint64_t head_logits_bytes = detail::checked_add_u64(
        detail::checked_mul_u64(rows, detail::checked_mul_u64(shape.vocab_size, sizeof(float))),
        detail::checked_mul_u64(rows, detail::checked_mul_u64(shape.topk_entries, sizeof(float))));

    const std::uint64_t epoch_bytes = detail::checked_mul_u64(2ULL, shape.epoch_packet_bytes);

    CohortArenaSpec spec;
    spec.max_verify_rows = shape.max_verify_rows;
    spec.max_concurrency = shape.max_concurrency;
    spec.alignment = shape.alignment;
    spec.budget_bytes = shape.budget_bytes;
    spec.region(ArenaRegion::hc_streams) = {hc_streams_bytes, shape.alignment};
    spec.region(ArenaRegion::gdn_scratch) = {gdn_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::qsa_scratch) = {qsa_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::moe_scratch) = {moe_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::head_logits_topk) = {head_logits_bytes, shape.alignment};
    spec.region(ArenaRegion::epoch_packets) = {epoch_bytes, kCohortMinAlign};
    return spec;
}

struct ArenaRegionSlice {
    std::uint64_t offset = 0ULL;
    std::uint64_t size = 0ULL;
    std::uint64_t aligned_size = 0ULL;
    std::size_t align = 0U;
    bool present = false;
};

// Deterministic byte-offset layout of the shared CohortExecutionArena.
class CohortExecutionArenaLayout {
public:
    CohortExecutionArenaLayout() = default;

    explicit CohortExecutionArenaLayout(const CohortArenaSpec& spec)
        : max_verify_rows_(spec.max_verify_rows),
          max_concurrency_(spec.max_concurrency),
          alignment_(spec.alignment),
          base_alignment_(spec.alignment),
          budget_bytes_(spec.budget_bytes) {
        if (max_verify_rows_ == 0U || max_verify_rows_ > kCohortMaxVerifyRows)
            throw std::invalid_argument("cohort arena layout: max_verify_rows must be in 1..64");
        if (max_concurrency_ == 0U || max_concurrency_ > kCohortMaxConcurrency)
            throw std::invalid_argument("cohort arena layout: max_concurrency must be in 1..64");
        if (!detail::is_power_of_two(alignment_) || alignment_ < kCohortMinAlign)
            throw std::invalid_argument("cohort arena layout: alignment must be power-of-two >= 128");
        if (budget_bytes_ == 0ULL)
            throw std::invalid_argument(
                "cohort arena layout: budget_bytes is not declared (configuration supplies it; "
                "kCohortBudgetUnbounded opts out)");

        std::uint64_t cursor = 0ULL;
        for (std::size_t i = 0; i < kArenaRegions; ++i) {
            const auto& req = spec.regions[i];
            const std::size_t reg_align = req.align == 0U ? alignment_ : req.align;
            if (!detail::is_power_of_two(reg_align) || reg_align < kCohortMinAlign)
                throw std::invalid_argument("cohort arena layout: region alignment must be power-of-two >= 128");
            const std::size_t effective_align = std::max(alignment_, reg_align);
            if (req.bytes == 0ULL) {
                slices_[i] = {0ULL, 0ULL, 0ULL, effective_align, false};
                continue;
            }
            // An offset aligned to a region's alignment gives an aligned address only when the base is
            // aligned to it as well, so the base requirement is the strictest present region.
            base_alignment_ = std::max(base_alignment_, effective_align);
            const std::uint64_t start = detail::align_up_u64(cursor, effective_align);
            const std::uint64_t span = detail::align_up_u64(req.bytes, effective_align);
            cursor = detail::checked_add_u64(start, span);
            slices_[i] = {start, req.bytes, span, effective_align, true};
            used_bytes_ = detail::checked_add_u64(used_bytes_, req.bytes);
        }
        total_bytes_ = cursor == 0ULL ? 0ULL : detail::align_up_u64(cursor, alignment_);
        if (total_bytes_ > budget_bytes_)
            throw std::invalid_argument("cohort arena layout: total_bytes exceeds budget_bytes");
    }

    [[nodiscard]] std::uint32_t max_verify_rows() const noexcept { return max_verify_rows_; }
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept { return max_concurrency_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }
    // Alignment the backing base address must have: max(alignment(), every present region's alignment).
    [[nodiscard]] std::size_t base_alignment() const noexcept { return base_alignment_; }
    [[nodiscard]] std::uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    [[nodiscard]] bool budget_bounded() const noexcept { return budget_bytes_ != kCohortBudgetUnbounded; }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return used_bytes_; }
    [[nodiscard]] std::uint64_t total_bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] std::uint64_t alignment_overhead_bytes() const noexcept { return total_bytes_ - used_bytes_; }
    [[nodiscard]] std::uint64_t remaining_budget_bytes() const noexcept {
        return budget_bytes_ > total_bytes_ ? budget_bytes_ - total_bytes_ : 0ULL;
    }

    [[nodiscard]] bool present(ArenaRegion r) const { return slice(r).present; }
    [[nodiscard]] std::uint64_t offset(ArenaRegion r) const {
        const auto& s = slice(r);
        if (!s.present) throw std::logic_error("cohort arena layout: requested region is absent");
        return s.offset;
    }
    [[nodiscard]] std::uint64_t size(ArenaRegion r) const { return slice(r).size; }
    [[nodiscard]] std::size_t region_alignment(ArenaRegion r) const { return slice(r).align; }
    [[nodiscard]] const ArenaRegionSlice& slice(ArenaRegion r) const {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena layout: invalid ArenaRegion");
        return slices_[idx];
    }

private:
    std::uint32_t max_verify_rows_ = 0U;
    std::uint32_t max_concurrency_ = 0U;
    std::size_t alignment_ = kCohortMinAlign;
    std::size_t base_alignment_ = kCohortMinAlign;
    std::uint64_t budget_bytes_ = 0ULL;
    std::uint64_t used_bytes_ = 0ULL;
    std::uint64_t total_bytes_ = 0ULL;
    std::array<ArenaRegionSlice, kArenaRegions> slices_{};
};

// Persistent per-slot state breakdown (decoupled from CohortExecutionArena).
struct PersistentSlotStateSpec {
    std::uint64_t recurrent_state_bytes = 0ULL;     // recurrent matrix
    std::uint64_t conv_history_bytes = 0ULL;        // convolution history
    std::uint64_t history_ring_bytes = 0ULL;        // device lookup ring
    std::uint64_t page_table_bytes = 0ULL;          // paged KV page table array
    std::uint64_t drafter_ring_bytes = 0ULL;        // optional leased block-drafter context ring

    [[nodiscard]] std::uint64_t total_bytes() const {
        return detail::checked_add_u64(
            recurrent_state_bytes,
            detail::checked_add_u64(
                conv_history_bytes,
                detail::checked_add_u64(history_ring_bytes,
                                        detail::checked_add_u64(page_table_bytes, drafter_ring_bytes))));
    }
};

// Budget accounting for the shared round scratch next to persistent per-slot state. The coupled
// figure it is compared with (round scratch charged once per slot) is supplied by the caller from
// the layout it replaces; none is compiled in.
struct CohortMemoryBudget {
    std::uint64_t shared_arena_bytes = 0ULL;
    std::uint64_t persistent_per_slot_bytes = 0ULL;
    std::uint64_t provisional_bank_bytes = 0ULL;

    [[nodiscard]] std::uint64_t total_bytes(std::uint32_t total_slots, std::uint32_t active_lanes) const {
        const auto slot_bytes = detail::checked_mul_u64(total_slots, persistent_per_slot_bytes);
        const auto bank_bytes = detail::checked_mul_u64(active_lanes, provisional_bank_bytes);
        return detail::checked_add_u64(shared_arena_bytes, detail::checked_add_u64(slot_bytes, bank_bytes));
    }

    [[nodiscard]] std::uint64_t coupled_bytes(std::uint32_t total_slots,
                                              std::uint64_t coupled_per_slot_scratch_bytes) const {
        const auto per_slot = detail::checked_add_u64(persistent_per_slot_bytes, coupled_per_slot_scratch_bytes);
        return detail::checked_mul_u64(total_slots, per_slot);
    }

    [[nodiscard]] std::uint64_t saved_bytes(std::uint32_t total_slots, std::uint32_t active_lanes,
                                            std::uint64_t coupled_per_slot_scratch_bytes) const {
        const auto coupled = coupled_bytes(total_slots, coupled_per_slot_scratch_bytes);
        const auto decoupled = total_bytes(total_slots, active_lanes);
        return coupled > decoupled ? coupled - decoupled : 0ULL;
    }
};

// Engine-owned shared round execution scratch arena. The caller supplies the backing base address
// (0 for a layout-only arena used for accounting), aligned to layout.base_alignment(), and the
// completion fence proving every submitted access finished. Lease and fence state is a PrefillArena.
class CohortExecutionArena {
public:
    using Fence = PrefillArena::Fence;
    // True while no other owner of the same storage holds or fences it. Empty = storage is not shared.
    using CoOwnerFree = std::function<bool()>;

    CohortExecutionArena(CohortExecutionArenaLayout layout, std::uintptr_t base_address, Fence fence,
                         CoOwnerFree co_owner_free = {})
        : layout_(checked_layout(std::move(layout), base_address)),
          base_address_(base_address),
          gate_(layout_.max_verify_rows(), layout_.max_concurrency(), std::move(fence)),
          co_owner_free_(std::move(co_owner_free)) {}

    CohortExecutionArena(const CohortExecutionArena&) = delete;
    CohortExecutionArena& operator=(const CohortExecutionArena&) = delete;

    class RoundLease {
    public:
        RoundLease(RoundLease&&) noexcept = default;
        RoundLease& operator=(RoundLease&&) = delete;

        // For synchronous callers that already proved all accesses completed. Any other exit
        // leaves the fence armed (PrefillArena::Lease).
        void complete() noexcept {
            gate_.complete();
            arena_ = nullptr;
        }

        [[nodiscard]] std::uint64_t round_id() const noexcept { return round_id_; }
        [[nodiscard]] std::uint32_t active_rows() const noexcept { return rows_; }
        [[nodiscard]] std::uint32_t active_lanes() const noexcept { return lanes_; }

        [[nodiscard]] std::uintptr_t region_address(ArenaRegion region) const {
            if (!arena_) throw std::logic_error("cohort arena lease: expired lease");
            if (arena_->base_address_ == 0U)
                throw std::logic_error("cohort arena lease: layout-only arena has no addresses");
            const std::uint64_t off = arena_->layout_.offset(region);
            if (off > std::numeric_limits<std::uintptr_t>::max() - arena_->base_address_)
                throw std::length_error("cohort arena lease: region address overflow");
            return arena_->base_address_ + static_cast<std::uintptr_t>(off);
        }

        template <class T = void>
        [[nodiscard]] T* region_ptr(ArenaRegion region) const {
            return reinterpret_cast<T*>(region_address(region));
        }

    private:
        friend class CohortExecutionArena;
        RoundLease(const CohortExecutionArena& arena, PrefillArena::Lease gate, std::uint64_t round_id,
                   std::uint32_t rows, std::uint32_t lanes) noexcept
            : arena_(&arena), gate_(std::move(gate)), round_id_(round_id), rows_(rows), lanes_(lanes) {}

        const CohortExecutionArena* arena_;
        PrefillArena::Lease gate_;
        std::uint64_t round_id_;
        std::uint32_t rows_;
        std::uint32_t lanes_;
    };

    // `lanes` names the slots the round touches (each < max_concurrency). A rejected request leaves
    // the current lease and fence untouched.
    template <std::ranges::forward_range Lanes>
    [[nodiscard]] std::optional<RoundLease> try_acquire(Lanes&& lanes, std::uint32_t round_rows) {
        if (co_owner_free_ && !co_owner_free_()) return std::nullopt;
        const auto active = static_cast<std::uint64_t>(std::ranges::distance(lanes));
        if (active > layout_.max_concurrency()) return std::nullopt;
        auto gate = gate_.try_acquire(lanes, round_rows);
        if (!gate) return std::nullopt;
        const auto active_lanes = static_cast<std::uint32_t>(active);
        ++rounds_executed_;
        peak_round_rows_ = std::max(peak_round_rows_, round_rows);
        peak_active_lanes_ = std::max(peak_active_lanes_, active_lanes);
        return RoundLease(*this, std::move(*gate), rounds_executed_, round_rows, active_lanes);
    }

    // Own lease and fence only. A co-owner of the same storage consults this before it borrows.
    [[nodiscard]] bool available() { return gate_.available(); }
    [[nodiscard]] bool can_retire(std::uint32_t lane) { return gate_.can_retire(lane); }

    [[nodiscard]] const CohortExecutionArenaLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::uintptr_t base_address() const noexcept { return base_address_; }
    [[nodiscard]] std::uint64_t rounds_executed() const noexcept { return rounds_executed_; }
    [[nodiscard]] std::uint32_t peak_round_rows() const noexcept { return peak_round_rows_; }
    [[nodiscard]] std::uint32_t peak_active_lanes() const noexcept { return peak_active_lanes_; }

private:
    [[nodiscard]] static CohortExecutionArenaLayout checked_layout(CohortExecutionArenaLayout layout,
                                                                 std::uintptr_t base_address) {
        const std::size_t need = layout.base_alignment();
        if (!detail::is_power_of_two(need) || need < kCohortMinAlign)
            throw std::invalid_argument("cohort arena: layout has no valid base alignment");
        if (base_address != 0U && (base_address & (static_cast<std::uintptr_t>(need) - 1U)) != 0U)
            throw std::invalid_argument(
                "cohort arena: base address violates the strictest region alignment (>= 128 bytes)");
        return layout;
    }

    CohortExecutionArenaLayout layout_;
    std::uintptr_t base_address_ = 0U;
    PrefillArena gate_;
    CoOwnerFree co_owner_free_;
    std::uint64_t rounds_executed_ = 0ULL;
    std::uint32_t peak_round_rows_ = 0U;
    std::uint32_t peak_active_lanes_ = 0U;
};

}  // namespace strix::session
