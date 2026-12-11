#pragma once

#include "strix/device/memory_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

// Row budget across lanes: how many verify rows each live lane gets in one batched cycle.
//
// A cycle pays a fixed cost once and a cost per physical row, so a row is worth buying while its
// chance of yielding a token, divided by its cost, beats the cycle's tokens per millisecond.
// plan_rows() is a pure host function: descriptors in, plan out. It decides scheduling only; every
// lane's tokens still come from its own rows, so any plan gives the ids of a solo run.
namespace strix::serve {

inline constexpr std::uint32_t kCohortServingSlots = 64U;
inline constexpr std::uint32_t kWideCohortServingSlots = 256U;

[[nodiscard]] bool wide_cohort_enabled();
[[nodiscard]] bool wide_cohort_admits(std::uint32_t slots, bool enabled);

struct CohortStepLimits {
    std::uint32_t tokens = 0;
    std::uint32_t sequences = 0;

    [[nodiscard]] constexpr std::uint32_t rows(std::uint32_t capacity) const noexcept {
        return tokens == 0U ? capacity : std::min(capacity, tokens);
    }

    [[nodiscard]] constexpr std::uint32_t slots(std::uint32_t capacity) const noexcept {
        return rows(sequences == 0U ? capacity : std::min(capacity, sequences));
    }
};

// Use the same startup limits for workspace reservation and request admission.
[[nodiscard]] CohortStepLimits resolve_cohort_step_limits(bool enabled, CohortStepLimits defaults = {});

struct CohortRowGeometry {
    std::uint32_t decode_rows;
    std::uint32_t short_verify_rows;
    std::uint32_t native_verify_rows;
    std::uint32_t split_decode_rows;  // 0 when a backend uses its plain decode width
    std::uint32_t slots;
    bool packed;
    bool wide_rows;
    bool wide_cohort_enabled;
    bool bind_split_verify_override = false;  // Explicit verify budget for split decode.
    // STRIX_HIP_VERIFY_ONE_PASS (hip_verify_one_pass_requested): a split backend with packed wide rows verifies a
    // whole speculative round (up to kVerifyOnePassMaxRows rows) in ONE packed pass instead of chunk-sized passes.
    bool one_pass_verify = false;
};

// Row ceiling of one armed verify pass: the widest packed tile MoE (pretile_wide 9..64), attention and head accept.
inline constexpr std::uint32_t kVerifyOnePassMaxRows = 64U;
inline constexpr auto kVerifyOnePassControl = "STRIX_HIP_VERIFY_ONE_PASS";

// Default OFF; FAST/TURBO only (EXACT keeps its placement). Lanes stay whole inside the pass and every row keeps its
// own arithmetic order, so arming it changes only how many weight sweeps one round costs.
[[nodiscard]] bool hip_verify_one_pass_requested(bool fast_or_turbo);

struct CohortRowPlan {
    std::uint32_t decode_pass;
    std::uint32_t verify_pass;
    std::uint32_t mixed_capacity;
    std::uint32_t round_limit;
    bool extend_mixed_to_chunk;
    bool wide_cohort;
    std::uint32_t one_pass_rows = 0U;  // armed one-pass verify floor of mixed_rows (0 = chunk-bound placement)

    [[nodiscard]] std::uint32_t mixed_rows(std::uint32_t chunk, std::uint32_t speculative_lanes,
                                           std::uint32_t window) const noexcept;
    [[nodiscard]] std::uint32_t round_rows(std::uint32_t offered) const noexcept {
        return std::min(offered, round_limit);
    }
};

// Keep the logical token limit separate from the backend's physical decode
// and verify widths. The short bodies remain available on a split round.
[[nodiscard]] CohortRowPlan plan_cohort_rows(CohortRowGeometry geometry, CohortStepLimits step,
    bool reserve_wide_verify, const char* legacy_verify_override = nullptr);

// A lane can contribute at most one window to a target pass. Saturate at
// the physical limit before multiplying, even for an unchecked caller offer.
[[nodiscard]] constexpr std::uint32_t cohort_verify_rows(
    std::uint32_t lanes, std::uint32_t window, std::uint32_t limit) noexcept {
    if (lanes == 0U || window == 0U) return 0U;
    return lanes > limit / window ? limit : lanes * window;
}

// Limit the requested window by the native workspace and the shared token budget.
// A native path may need to reserve its short workspace even for a smaller logical budget.
[[nodiscard]] constexpr std::uint32_t cohort_target_rows(CohortStepLimits step, std::uint32_t native_rows,
    std::uint32_t short_rows, std::uint32_t lanes, std::uint32_t window) noexcept {
    const auto wanted = cohort_verify_rows(lanes, window, step.rows(native_rows));
    return std::min(native_rows, std::max(short_rows, wanted));
}

[[nodiscard]] CohortStepLimits cohort_startup_step_limits();

// Every active lane gets an anchor. Some schedulers also require enough
// remaining rows to give every lane a draft before enabling speculation.
[[nodiscard]] constexpr std::uint32_t cohort_draft_rows(std::uint32_t active, std::uint32_t rows,
                                                        bool require_one_per_lane) {
    if (active == 0 || active >= rows) return 0;
    const std::uint32_t extra = rows - active;
    return require_one_per_lane && extra < active ? 0U : extra;
}

// Flat or page-rounded bytes for one promised context, including fixed lane state.
[[nodiscard]] constexpr std::optional<std::uint64_t> cohort_lane_bytes(
    std::uint64_t positions, std::uint64_t page_rows, std::uint64_t page_bytes, std::uint64_t lane_bytes) noexcept {
    if (page_rows == 0U) return std::nullopt;
    const auto pages = positions / page_rows + (positions % page_rows != 0U ? 1U : 0U);
    if (page_bytes != 0U && pages > (std::numeric_limits<std::uint64_t>::max() - lane_bytes) / page_bytes)
        return std::nullopt;
    return lane_bytes + pages * page_bytes;
}

// Capacity of equal-sized physical KV slots. The forward must fit every live
// slot with at least one row. A zero cap means use all affordable slots.
[[nodiscard]] std::uint32_t fixed_kv_slots(std::uint64_t budget, std::uint64_t slot_bytes,
                                          std::uint32_t rows, std::uint32_t cap = 0);

// Admit resident slots after weights and workspace. Linear slots already
// paid for slot zero. Lazy slots reserve the full worst case from remaining
// memory. Leave one eighth of that memory for runtime headroom.
[[nodiscard]] constexpr std::uint64_t resident_memory_headroom(std::uint64_t free) noexcept {
    return free / 8U;
}

[[nodiscard]] constexpr std::uint64_t resident_device_free(
    std::uint64_t free, std::uint64_t total, std::uint64_t limit) noexcept {
    const auto used = total - std::min(total, free);
    return limit == 0U ? free : std::min(free, limit > used ? limit - used : 0U);
}

// A lazy lane on integrated memory must also leave this much of the shared pool: GTT pages are invisible to the OOM
// killer, so free/8 alone (which shrinks with what is left) is no protection for the host.
inline constexpr std::uint64_t kResidentHostFloor = std::uint64_t{6U} << 30U;

// True when a lane of `needed` bytes keeps the relative headroom of the device budget and, on integrated memory
// (`integrated`), the fixed host floor of the shared pool (`pool_free`: min(device free, host available)).
[[nodiscard]] constexpr bool resident_lane_fits(std::uint64_t free, std::uint64_t pool_free, std::uint64_t needed,
                                                bool integrated) noexcept {
    if (needed > free - resident_memory_headroom(free)) return false;
    return !integrated || (pool_free >= needed && pool_free - needed >= kResidentHostFloor);
}

void report_resident_budget(const device::MemoryBudgetSnapshot& memory,
    unsigned admitted, unsigned requested, std::uint64_t pretile, std::uint64_t window_programs);

[[nodiscard]] std::uint32_t resident_kv_slots(std::uint64_t free, std::uint64_t total,
    std::uint64_t device_limit, std::uint64_t kv_limit, std::uint64_t slot_bytes, std::uint32_t rows,
    bool first_slot_charged = true);

// A fresh memory budget refused a device allocation before calling the runtime.
struct ResidentKvCapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ResidentSlotFootprint {
    std::uint64_t bytes = 0;          // full per-slot promise, including lazy backing and scratch
    std::uint64_t first_resident = 0; // bytes of that promise already charged to the observed free pool
    std::uint64_t draft_bytes = 0;    // part of bytes only promised to the first draft_slots
    std::uint32_t draft_slots = 0;

    [[nodiscard]] constexpr std::uint64_t bytes_for_slot(std::uint32_t slot) const {
        return slot < draft_slots ? bytes : bytes - draft_bytes;
    }

    [[nodiscard]] constexpr std::uint64_t reserved_bytes(std::uint32_t slots) const {
        const auto drafting = std::min(slots, draft_slots);
        constexpr auto max = std::numeric_limits<std::uint64_t>::max();
        const auto plain = bytes - draft_bytes;
        if (slots != 0U && plain > max / slots) return max;
        const auto base = plain * slots;
        if (drafting != 0U && draft_bytes > (max - base) / drafting) return max;
        return base + draft_bytes * drafting;
    }
};

[[nodiscard]] std::uint32_t resident_kv_slots(std::uint64_t free, std::uint64_t total,
    std::uint64_t device_limit, std::uint64_t kv_limit, ResidentSlotFootprint slot, std::uint32_t rows);

// resident_kv_slots beside an optional resident plane (`plane_bytes`, already allocated when `free` was read) that only
// speeds a path whose result is the same without it (e.g. an EXACT screened greedy head plane): the plane stays only
// when it costs no slot. Releasing it would return its bytes to `free` (never past `total`); when that admits more
// slots, keep_plane is false and `slots` is the count without the plane, so the caller releases the plane before it
// commits the slots. plane_bytes 0: resident_kv_slots, keep_plane false.
struct PlaneKvSlots {
    std::uint32_t slots = 0;
    bool keep_plane = false;
};
[[nodiscard]] PlaneKvSlots resident_kv_slots_with_plane(std::uint64_t free, std::uint64_t total,
    std::uint64_t device_limit, std::uint64_t kv_limit, std::uint64_t slot_bytes, std::uint32_t rows,
    std::uint64_t plane_bytes, bool first_slot_charged = true);
[[nodiscard]] PlaneKvSlots resident_kv_slots_with_plane(std::uint64_t free, std::uint64_t total,
    std::uint64_t device_limit, std::uint64_t kv_limit, ResidentSlotFootprint slot, std::uint32_t rows,
    std::uint64_t plane_bytes);

struct ResidentKvPlan {
    std::uint32_t slots = 0;
    bool keep_plane = false;
    bool keep_window_programs = false;
};

struct ResidentKvBudget {
    std::uint64_t device_limit;
    std::uint64_t kv_limit;
    std::uint32_t slots;

    // The free-memory snapshot includes the plane and the resident portion of
    // slot zero. Window bytes and the reserved prefix are additional charges.
    // The optional programs yield to slots, the admitted plane and the prefix.
    [[nodiscard]] ResidentKvPlan plan(std::uint64_t free, std::uint64_t total, ResidentSlotFootprint footprint,
        std::uint64_t plane, std::optional<std::uint64_t> window_program_bytes = std::nullopt,
        std::uint64_t prefix_bytes = 0U) const;

    // Upper bound used before allocating a larger prompt chunk. Replace only
    // the already charged part of the incumbent slot before recounting.
    [[nodiscard]] std::uint32_t replacement_slots(std::uint64_t free, std::uint64_t total,
        std::uint64_t incumbent_resident, ResidentSlotFootprint candidate, std::uint64_t plane) const;

    [[nodiscard]] bool retry_without_windows(std::uint32_t admitted, bool explicit_slots, bool preserve_taps) const {
        return explicit_slots && admitted < slots && !preserve_taps;
    }
};

template <class Decoder, class Memory, class ReadMemory>
std::uint32_t admit_resident_kv_slots(Decoder& decoder, Memory& memory, ReadMemory read_memory,
                                      ResidentKvBudget budget, ResidentSlotFootprint footprint) {
    const auto plane = decoder.screen_device_bytes();
    const auto result = budget.plan(memory.free, memory.total, footprint, plane);
    if (plane != 0U && !result.keep_plane) {
        decoder.release_screen();
        if (decoder.screen_device_bytes() == 0U) {
            memory = read_memory();
            // Lazy budget replans on the released plane; OFF keeps the incumbent's first plan.
            if (device::served_kv_lazy()) return budget.plan(memory.free, memory.total, footprint, 0U).slots;
        }
    }
    return result.slots;
}

template <class Plan, class Bind>
std::uint32_t admit_resident_tap_rows(std::uint32_t preferred, std::uint32_t fallback, bool preserve_capacity,
                                       Plan plan, Bind bind) {
    if (preferred == 0U) return 0U;
    const auto incumbent = plan();
    const auto fits = [&](std::uint32_t rows) {
        bind(rows);
        const auto candidate = plan();
        return preserve_capacity ? incumbent.slots == candidate.slots && incumbent.keep_plane == candidate.keep_plane
                                 : candidate.slots != 0U;
    };
    if (fits(preferred)) return preferred;
    if (preserve_capacity && fallback < preferred && fits(fallback)) return fallback;
    bind(0U);
    return 0U;
}

// Cycle time model: fixed_ms + row_ms * rows + lane_ms * running lanes + draft_row_ms * drafted rows,
// plus draft_fixed_ms when any extra row is bought. A lane with r rows drafts r - 1 of them.
struct CycleCost {
    double fixed_ms = 48;
    double row_ms = 7.5;
    double lane_ms = 0;
    double draft_row_ms = 0;
    double draft_fixed_ms = 0;
    // Warm target wall by physical rows - 1, excluding proposals. An absent
    // entry uses the linear cost above.
    std::span<const double> measured_verify_ms{};
};

struct LaneDemand {
    std::uint32_t lane = 0;              // caller's lane id; ties break by it, then by position
    std::uint32_t remaining_tokens = 0;  // tokens the request may still emit; 0 = nothing to run
    std::uint32_t min_rows = 1;          // physical rows a running lane must hold (0 is read as 1)
    std::uint32_t max_rows = 1;          // window rows, draft depth + 1, engine segment limit
    // accept[k] = P(row k+1 yields a token | rows 1..k did). accept[0] belongs to the first row,
    // which is 1 for a lane whose first row is its committed target row. Missing entries: the
    // first row counts as certain, later rows use accept_prior. Values are clamped to [0, 1].
    std::span<const float> accept;
    double waited_ms = 0;                // time since this lane last ran; parked lanes age
    // Drain pacing only (RowLimits::drain): expected tokens per cycle the lane sustains when it gets every row it
    // offers, the caller's running estimate (one cycle's offer comes and goes); <= 0 = this cycle's offer.
    double rate = 0;
};

struct RowLimits {
    std::uint32_t rows_per_forward = 0;     // physical rows one forward can hold; 0 = no limit
    std::span<const std::uint32_t> totals;  // qualified physical totals, e.g. {4, 8, 16, 32}; empty = any
    std::uint32_t max_lanes = 0;            // lanes one cycle can run; 0 = no limit
    double max_cycle_ms = 0;                // per-token latency guard on the planned cycle; <= 0 = none
    // No request waits for a lane: the lanes drain, and the cohort ends when its slowest lane ends. An extra row
    // then shortens the run only on a lane that would otherwise end last; on a lane that ends earlier at its
    // minimum rows a yielded token only removes that lane's own later row (step 4 below).
    bool drain = false;
    // Price equal-width windows over the admitted lanes together. If their
    // mandatory rows differ, use the ordinary ragged planner.
    bool uniform_windows = false;
};

struct RowPlan {
    std::vector<std::uint32_t> rows;  // one entry per demand, in input order; 0 = parked this cycle
    double expected_tokens = 0;
    double expected_ms = 0;           // 0 when no lane runs
};

// A repeated caller may retain the solver's buffers and result between forward rounds.
// The returned plan is valid until this planner is called again.
class RowPlanner {
public:
    const RowPlan& plan(std::span<const LaneDemand> demands, const CycleCost& cost, const RowLimits& limits,
                        double accept_prior = 0.8);

private:
    struct Lane {
        std::size_t index = 0;
        std::uint32_t id = 0, min_rows = 1, max_rows = 1, useful_cap = 0;
        double waited_ms = 0.0;
    };
    struct Growth {
        double value = 0.0;
        std::uint32_t row = 0;
        std::size_t lane = 0;
        std::uint32_t id = 0;
    };

    std::vector<Lane> waiting_, admitted_;
    std::vector<Growth> growth_;
    RowPlan result_;

    friend RowPlan plan_rows(std::span<const LaneDemand>, const CycleCost&, const RowLimits&, double);
};

// Deterministic.
// 1. Admission: lanes with tokens left are taken longest-waiting first (then lane id) while the lane
//    limit and the minimum rows fit; the rest are parked. A parked lane's waited_ms keeps growing in
//    the caller, so it moves to the front and cannot starve.
// 2. Growth: rows beyond the minimum are ranked by the chance that they yield a token. The plan takes
//    the prefix of that ranking with the most expected tokens per millisecond (fewest rows on a tie),
//    never more rows than max_rows or remaining_tokens.
// 3. Qualified totals and the latency guard restrict which prefix lengths are allowed, so the rows
//    dropped to reach a total are always the lowest-value ones. If no length is allowed, the
//    shortest-waiting lane is parked and the plan is redone. A single lane that still cannot meet the
//    limits runs with its minimum rows (padded up to the smallest reachable qualified total).
// 4. Drain pacing (limits.drain): before growth, each lane with tokens left gets its expected cycles to the end
//    with every row it offers, remaining_tokens / rate (rate <= 0: expected tokens at max_rows); the largest is the
//    drain bound. A lane whose remaining tokens at its minimum rows alone end strictly within that bound gets no rows
//    beyond the minimum (its lead stays bounded; it drafts again once the slowest lane catches up). The slowest
//    lane(s) keep the full economics, so a single lane plans as without drain.
// min_rows is physical: a lane with fewer tokens left than min_rows still gets min_rows, and only
// the rows that can yield a token count towards expected_tokens.
RowPlan plan_rows(std::span<const LaneDemand> demands, const CycleCost& cost, const RowLimits& limits,
                  double accept_prior = 0.8);

// Lanes that may draft in one forward of `rows_per_forward` physical rows: every one of them can still hold its
// committed row plus at least `min_draft_rows` drafts. A larger forward (more rows) lets more live lanes speculate;
// the planner still buys each draft row by its cost. 0 rows: 0.
[[nodiscard]] constexpr std::uint32_t drafting_lanes(std::uint32_t rows_per_forward, std::uint32_t min_draft_rows = 1) noexcept {
    return rows_per_forward / (1U + min_draft_rows);
}

}  // namespace strix::serve
