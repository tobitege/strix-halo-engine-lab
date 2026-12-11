#include "strix/serve/row_budget.hpp"
#include "strix/profile/decline.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/cohort_window_plan.hpp"
#include "strix/spec/selector/arm_selector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <cstddef>
#include <limits>
#include <utility>

namespace strix::serve {

bool wide_cohort_enabled() {
    return envcfg::flag("STRIX_SERVE_WIDE_COHORT", true);
}

bool wide_cohort_admits(std::uint32_t slots, bool enabled) {
    if (!enabled) return false;
    const auto minimum = envcfg::flag("STRIX_SERVE_C64_WIDE_ROWS", true)
        ? kCohortServingSlots : kCohortServingSlots + 1U;
    return slots >= minimum;
}

CohortStepLimits resolve_cohort_step_limits(bool enabled, CohortStepLimits defaults) {
    if (!enabled) return {};
    return {
        envcfg::number<std::uint32_t>("STRIX_SERVE_MAX_NUM_BATCHED_TOKENS", defaults.tokens, 0U, UINT32_MAX),
        envcfg::number<std::uint32_t>("STRIX_SERVE_MAX_NUM_SEQS", defaults.sequences, 0U, UINT32_MAX),
    };
}

CohortStepLimits cohort_startup_step_limits() {
    return resolve_cohort_step_limits(envcfg::flag("STRIX_SERVE_UNIFIED_TOKEN_BUDGET", true));
}

CohortRowPlan plan_cohort_rows(CohortRowGeometry geometry, CohortStepLimits step, bool reserve_wide_verify,
                              const char* legacy_verify_override) {
    const bool wide = wide_cohort_admits(geometry.slots, geometry.wide_cohort_enabled);
    const bool split_backend = geometry.split_decode_rows != 0U;
    const auto verify_limit = step.rows(geometry.wide_cohort_enabled ? geometry.native_verify_rows :
                                        std::min(geometry.native_verify_rows, 512U));
    std::uint32_t verify_override = 0U;
    const bool native_verify = !split_backend || geometry.wide_rows;
    if (geometry.packed && (native_verify || geometry.bind_split_verify_override)) {
        constexpr auto primary = "STRIX_SERVE_MIXED_VERIFY_ROWS";
        const auto* name = legacy_verify_override && !envcfg::lookup_unrecorded(primary) ? legacy_verify_override : primary;
        const auto fallback = native_verify && wide && reserve_wide_verify ? verify_limit : 0U;
        verify_override = envcfg::number<std::uint32_t>(name, fallback, 0U, verify_limit);
    }
    const bool extend_mixed = geometry.wide_rows && verify_override == 0U;
    const bool one_pass = geometry.one_pass_verify && split_backend && geometry.packed && geometry.wide_rows;
    return {
        .decode_pass = split_backend && geometry.packed && !geometry.wide_rows
            ? std::min(geometry.decode_rows, geometry.split_decode_rows) : geometry.decode_rows,
        .verify_pass = split_backend ? geometry.decode_rows : std::max(std::min(geometry.decode_rows, exec::kStepMaskRows),
                                                                      verify_override),
        .mixed_capacity = std::max({geometry.short_verify_rows, verify_override, extend_mixed ? geometry.decode_rows : 0U}),
        .round_limit = wide ? step.rows(exec::kCohortTableMaxRows) : UINT32_MAX,
        .extend_mixed_to_chunk = extend_mixed,
        .wide_cohort = wide,
        .one_pass_rows = one_pass ? step.rows(kVerifyOnePassMaxRows) : 0U,
    };
}

bool hip_verify_one_pass_requested(bool fast_or_turbo) {
    return fast_or_turbo && envcfg::flag(kVerifyOnePassControl, false, EnvFlagMatch::exact);
}

std::uint32_t CohortRowPlan::mixed_rows(std::uint32_t chunk, std::uint32_t speculative_lanes,
                                      std::uint32_t window) const noexcept {
    const auto chunk_capacity = extend_mixed_to_chunk ? std::max(mixed_capacity, chunk) : mixed_capacity;
    const auto capacity = std::max(chunk_capacity, one_pass_rows);
    return speculative_lanes > 1U ? cohort_window_rows(speculative_lanes, window, capacity) : 0U;
}

std::uint32_t fixed_kv_slots(std::uint64_t budget, std::uint64_t slot_bytes, std::uint32_t rows, std::uint32_t cap) {
    if (slot_bytes == 0) return 0;
    const auto affordable = std::min<std::uint64_t>(budget / slot_bytes, rows);
    return static_cast<std::uint32_t>(cap == 0 ? affordable : std::min<std::uint64_t>(affordable, cap));
}

void report_resident_budget(const device::MemoryBudgetSnapshot& memory,
                                   unsigned admitted, unsigned requested, std::uint64_t pretile,
                                   std::uint64_t window_programs) {
    constexpr double gib = 1073741824.0;
    const auto host_gib = memory.host_available ? static_cast<double>(*memory.host_available) / gib : -1.0;
    const auto headroom = resident_memory_headroom(memory.free);
    std::fprintf(stderr,
        "strix-resident-budget/v1 slots=%u requested=%u device_free_gib=%.3f host_available_gib=%.3f "
        "effective_free_gib=%.3f headroom_gib=%.3f pretile_reserved=%llu pretile_used=%llu "
        "window_programs_used=%llu\n", admitted, requested, static_cast<double>(memory.device_free) / gib,
        host_gib, static_cast<double>(memory.free) / gib, static_cast<double>(headroom) / gib,
        static_cast<unsigned long long>(pretile), static_cast<unsigned long long>(pretile),
        static_cast<unsigned long long>(window_programs));
    if (admitted < requested)
        profile::record_decline({"resident-slots", std::to_string(requested), std::to_string(admitted),
            profile::DeclineOrigin::backend, "resident memory budget", "available memory after headroom"}, std::cerr);
}

std::uint32_t resident_kv_slots(std::uint64_t free, std::uint64_t total, std::uint64_t device_limit,
                               std::uint64_t kv_limit, std::uint64_t slot_bytes, std::uint32_t rows,
                               bool first_slot_charged) {
    return resident_kv_slots(free, total, device_limit, kv_limit,
                             {slot_bytes, first_slot_charged ? slot_bytes : 0U}, rows);
}

std::uint32_t resident_kv_slots(std::uint64_t free, std::uint64_t total, std::uint64_t device_limit,
                               std::uint64_t kv_limit, ResidentSlotFootprint slot, std::uint32_t rows) {
    if (free > total || slot.draft_bytes > slot.bytes || slot.first_resident > slot.bytes_for_slot(0U) ||
        slot.first_resident > total - free) return 0U;
    if (device_limit != 0U && device_limit < total) {
        const auto used = total - free;
        if (used > device_limit) return 0;
        free = device_limit - used;
    }
    // Include the first slot in the returned capacity. Its bytes may already
    // be charged in 'used'. The explicit KV cap covers every admitted slot.
    const auto slot_budget = free - resident_memory_headroom(free) + slot.first_resident;
    const auto available = kv_limit == 0U ? slot_budget : std::min(kv_limit, slot_budget);
    if (slot.draft_bytes == 0U)
        return fixed_kv_slots(available, slot.bytes, rows);
    const auto draft = fixed_kv_slots(available, slot.bytes, std::min(rows, slot.draft_slots));
    if (draft < slot.draft_slots || draft == rows) return draft;
    return draft + fixed_kv_slots(available - slot.reserved_bytes(draft), slot.bytes - slot.draft_bytes, rows - draft);
}

PlaneKvSlots resident_kv_slots_with_plane(std::uint64_t free, std::uint64_t total, std::uint64_t device_limit,
                                          std::uint64_t kv_limit, std::uint64_t slot_bytes, std::uint32_t rows,
                                          std::uint64_t plane_bytes, bool first_slot_charged) {
    return resident_kv_slots_with_plane(free, total, device_limit, kv_limit,
        {slot_bytes, first_slot_charged ? slot_bytes : 0U}, rows, plane_bytes);
}

PlaneKvSlots resident_kv_slots_with_plane(std::uint64_t free, std::uint64_t total, std::uint64_t device_limit,
                                          std::uint64_t kv_limit, ResidentSlotFootprint slot, std::uint32_t rows,
                                          std::uint64_t plane_bytes) {
    const auto with_plane = resident_kv_slots(free, total, device_limit, kv_limit, slot, rows);
    if (plane_bytes == 0U) return {with_plane, false};
    if (free > total || slot.first_resident > total - free) return {};
    const auto releasable = total - free - slot.first_resident;
    const auto without = resident_kv_slots(free + std::min(plane_bytes, releasable), total, device_limit, kv_limit,
                                           slot, rows);
    return without > with_plane ? PlaneKvSlots{without, false} : PlaneKvSlots{with_plane, true};
}

ResidentKvPlan ResidentKvBudget::plan(std::uint64_t free, std::uint64_t total, ResidentSlotFootprint footprint,
    std::uint64_t plane, std::optional<std::uint64_t> window_program_bytes, std::uint64_t prefix_bytes) const {
    const auto incumbent = resident_kv_slots_with_plane(free, total, device_limit, kv_limit, footprint, slots, plane);
    ResidentKvPlan result{incumbent.slots, incumbent.keep_plane, false};
    if (!window_program_bytes || result.slots == 0U) return result;
    if (!result.keep_plane) free += std::min(plane, total - free - footprint.first_resident);
    if (prefix_bytes <= free && *window_program_bytes <= free - prefix_bytes) {
        const auto remaining = free - prefix_bytes - *window_program_bytes;
        result.keep_window_programs =
            resident_kv_slots(remaining, total, device_limit, kv_limit, footprint, slots) == result.slots;
    }
    return result;
}

std::uint32_t ResidentKvBudget::replacement_slots(std::uint64_t free, std::uint64_t total,
    std::uint64_t incumbent_resident, ResidentSlotFootprint candidate, std::uint64_t plane) const {
    if (free > total || incumbent_resident > total - free) return 0U;
    const auto before_slot = free + incumbent_resident;
    const auto candidate_free = before_slot > candidate.first_resident ? before_slot - candidate.first_resident : 0U;
    return plan(candidate_free, total, candidate, plane).slots;
}

namespace {

double clean(double value) { return std::isfinite(value) && value > 0 ? value : 0.0; }

double clamp01(double value, double fallback) {
    if (!std::isfinite(value)) return fallback;
    return std::clamp(value, 0.0, 1.0);
}

// Conditional acceptance of row `row` (0-based) of one lane.
double accept_at(const LaneDemand& demand, std::uint32_t row, double prior) {
    if (row < demand.accept.size()) return clamp01(static_cast<double>(demand.accept[row]), prior);
    return row == 0 ? 1.0 : prior;
}

bool qualified(std::uint32_t total, const RowLimits& limits) {
    if (limits.rows_per_forward != 0 && total > limits.rows_per_forward) return false;
    if (limits.totals.empty()) return true;
    return std::find(limits.totals.begin(), limits.totals.end(), total) != limits.totals.end();
}

struct Solver {
    std::span<const LaneDemand> demands;
    CycleCost cost;
    const RowLimits& limits;
    double prior;

    double cycle_ms(std::size_t lanes, std::uint32_t rows) const {
        // Every running lane holds at least one row, so rows >= lanes.
        const double measured = rows <= cost.measured_verify_ms.size() ? clean(cost.measured_verify_ms[rows - 1U]) : 0.0;
        const double verify_ms = measured > 0.0 ? measured :
            cost.fixed_ms + cost.row_ms * rows + cost.lane_ms * static_cast<double>(lanes) +
            cost.draft_row_ms * static_cast<double>(rows - lanes);
        return verify_ms + (rows > lanes ? cost.draft_fixed_ms : 0.0);
    }

    // Plans the admitted lanes. `relaxed` ignores the latency guard and accepts an unqualified
    // minimum; it is used only for a single lane that cannot meet the limits.
    template<class Lane, class Growth>
    bool solve(const std::vector<Lane>& lanes, bool relaxed, RowPlan& plan, std::vector<Growth>& growth) const {
        std::uint32_t min_total = 0;
        double min_tokens = 0;
        growth.clear();
        const auto common_min = lanes.front().min_rows;
        const bool uniform = limits.uniform_windows && std::all_of(lanes.begin(), lanes.end(), [&](const Lane& lane) {
            return lane.min_rows == common_min;
        });
        std::uint32_t common_max = ~0U;
        if (uniform) {
            for (const auto& lane : lanes)
                common_max = std::min(common_max, std::min(lane.max_rows, std::max(common_min, lane.useful_cap)));
        }
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const Lane& lane = lanes[i];
            const LaneDemand& demand = demands[lane.index];
            min_total += lane.min_rows;
            const std::uint32_t top = std::min(common_max, std::min(lane.max_rows, std::max(lane.min_rows, lane.useful_cap)));
            double value = 1.0;
            for (std::uint32_t row = 0; row < top; ++row) {
                value *= accept_at(demand, row, prior);
                if (row < lane.min_rows) {
                    if (row < lane.useful_cap) min_tokens += value;
                } else {
                    growth.push_back({value, row, i, lane.id});
                }
            }
        }
        // Uniform windows buy a complete depth at once. Otherwise values
        // never rise along a lane, so ranking by value preserves row order.
        std::sort(growth.begin(), growth.end(), [uniform](const Growth& a, const Growth& b) {
            if (uniform && a.row != b.row) return a.row < b.row;
            if (a.value != b.value) return a.value > b.value;
            if (a.row != b.row) return a.row < b.row;
            if (a.id != b.id) return a.id < b.id;
            return a.lane < b.lane;
        });

        const double floor_ms = 1e-9;
        spec::PricedDepth best;
        double tokens = min_tokens;
        for (std::size_t extra = 0; extra <= growth.size(); ++extra) {
            if (extra != 0) tokens += growth[extra - 1].value;
            if (uniform && extra % lanes.size() != 0) continue;
            const std::uint32_t total = min_total + static_cast<std::uint32_t>(extra);
            if (limits.rows_per_forward != 0 && total > limits.rows_per_forward) break;
            const double ms = std::max(cycle_ms(lanes.size(), total), floor_ms);
            if (relaxed) {
                // Smallest qualified total wins; the bare minimum stands when none is reachable.
                if (qualified(total, limits)) { best = {extra, tokens, ms}; break; }
                if (extra == 0) best = {0, tokens, ms};
                continue;
            }
            if (!qualified(total, limits)) continue;
            if (limits.max_cycle_ms > 0 && ms > limits.max_cycle_ms) continue;
            best.consider(extra, tokens, ms);
        }
        if (best.ms == 0.0) return false;

        std::fill(plan.rows.begin(), plan.rows.end(), 0u);
        for (const Lane& lane : lanes) plan.rows[lane.index] = lane.min_rows;
        for (std::size_t extra = 0; extra < best.depth; ++extra) ++plan.rows[lanes[growth[extra].lane].index];
        plan.expected_tokens = best.tokens;
        plan.expected_ms = cycle_ms(lanes.size(), min_total + static_cast<std::uint32_t>(best.depth));
        return true;
    }
};

// Expected tokens of one cycle in which the lane holds `rows` rows (only rows below useful_cap can yield).
template<class Lane>
double expected_tokens(const LaneDemand& demand, const Lane& lane, std::uint32_t rows, double prior) {
    double value = 1.0, tokens = 0.0;
    for (std::uint32_t row = 0; row < std::min(rows, lane.useful_cap); ++row) {
        value *= accept_at(demand, row, prior);
        tokens += value;
    }
    return tokens;
}

// Step 4 of plan_rows (row_budget.hpp): the drain bound is the largest expected number of cycles to the end with
// every offered row; a lane that ends within it at its minimum rows keeps only its minimum.
template<class Lane>
void pace_drain(std::span<const LaneDemand> demands, std::vector<Lane>& lanes, double prior) {
    double bound = 0.0;
    for (const Lane& lane : lanes) {
        const LaneDemand& demand = demands[lane.index];
        const double full = std::isfinite(demand.rate) && demand.rate > 0.0
                                ? demand.rate
                                : expected_tokens(demand, lane, lane.max_rows, prior);
        if (full > 0.0) bound = std::max(bound, static_cast<double>(lane.useful_cap) / full);
    }
    for (Lane& lane : lanes) {
        if (lane.max_rows == lane.min_rows) continue;
        const double base = expected_tokens(demands[lane.index], lane, lane.min_rows, prior);
        if (base > 0.0 && static_cast<double>(lane.useful_cap) < bound * base) lane.max_rows = lane.min_rows;
    }
}

}  // namespace

RowPlan plan_rows(std::span<const LaneDemand> demands, const CycleCost& cost, const RowLimits& limits,
                  double accept_prior) {
    RowPlanner planner;
    planner.plan(demands, cost, limits, accept_prior);
    return std::move(planner.result_);
}

PricedCohortWindows price_cohort_windows(
    std::span<const LaneDemand> lanes, std::span<const CohortWindowBudget> offers,
    const CycleCost& cost, double accept_prior, double switch_margin) {
    PricedCohortWindows best;
    double best_rate = -1.0;
    RowPlanner planner;
    std::vector<double> cycle_ms(cost.measured_verify_ms.size());
    auto pass_cost = cost;
    pass_cost.measured_verify_ms = cycle_ms;
    for (const auto offer : offers) {
        if (offer.rows == 0U || offer.lanes == 0U) continue;
        const auto passes = cohort_window_passes(static_cast<std::uint32_t>(lanes.size()), offer);
        PricedCohortWindows candidate{offer.rows, offer.lanes, {}};
        candidate.rows.reserve(lanes.size());
        double ms = 0.0, tokens = 0.0;
        RowLimits limits;
        limits.rows_per_forward = offer.rows;
        for (unsigned pass = 0; pass < passes.count; ++pass) {
            const auto count = passes.rows(pass);
            for (std::size_t i = 0; i < cycle_ms.size(); ++i) {
                const double verify = cost.measured_verify_ms[i];
                // RowPlanner's width quote replaces the linear term for that
                // width. Add the price of drafts above this pass's anchors.
                cycle_ms[i] = i + 1U >= count
                    ? verify + cost.draft_row_ms * static_cast<double>(i + 1U - count)
                    : 0.0;
            }
            const auto& rows = planner.plan(lanes.subspan(passes.first(pass), count), pass_cost, limits, accept_prior);
            ms += rows.expected_ms;
            tokens += rows.expected_tokens;
            candidate.rows.insert(candidate.rows.end(), rows.rows.begin(), rows.rows.end());
        }
        const double rate = ms > 0.0 ? tokens / ms : 0.0;
        if (rate > best_rate * (1.0 + switch_margin)) {
            best_rate = rate;
            best = std::move(candidate);
        }
    }
    return best;
}

const RowPlan& RowPlanner::plan(std::span<const LaneDemand> demands, const CycleCost& cost, const RowLimits& limits,
                               double accept_prior) {
    result_.rows.assign(demands.size(), 0u);
    result_.expected_tokens = result_.expected_ms = 0.0;
    const double prior = clamp01(accept_prior, 0.8);
    const Solver solver{demands,
                        {clean(cost.fixed_ms), clean(cost.row_ms), clean(cost.lane_ms), clean(cost.draft_row_ms),
                         clean(cost.draft_fixed_ms), cost.measured_verify_ms},
                        limits, prior};

    // When every lane offers only its certain row and all fit, their priority
    // order cannot affect the allocation or the expected token count.
    static const bool plain_round = envcfg::flag("STRIX_SERVE_PLAIN_ROW_PLAN", false, EnvFlagMatch::exact);
    if (plain_round && !demands.empty() && demands.size() <= std::numeric_limits<std::uint32_t>::max() &&
        (limits.max_lanes == 0U || demands.size() <= limits.max_lanes)) {
        const auto rows = static_cast<std::uint32_t>(demands.size());
        if (qualified(rows, limits) && std::ranges::all_of(demands, [](const LaneDemand& demand) {
                return demand.remaining_tokens != 0U && demand.min_rows <= 1U && demand.max_rows <= 1U &&
                       (demand.accept.empty() || demand.accept.front() == 1.0F);
            })) {
            const double ms = solver.cycle_ms(rows, rows);
            if (!(limits.max_cycle_ms > 0.0 && std::max(ms, 1e-9) > limits.max_cycle_ms)) {
                std::ranges::fill(result_.rows, 1U);
                result_.expected_tokens = rows;
                result_.expected_ms = ms;
                return result_;
            }
        }
    }

    waiting_.clear();
    waiting_.reserve(demands.size());
    for (std::size_t i = 0; i < demands.size(); ++i) {
        const LaneDemand& demand = demands[i];
        if (demand.remaining_tokens == 0) continue;
        Lane lane;
        lane.index = i;
        lane.id = demand.lane;
        lane.min_rows = std::max<std::uint32_t>(demand.min_rows, 1);
        lane.max_rows = std::max(demand.max_rows, lane.min_rows);
        lane.useful_cap = demand.remaining_tokens;
        lane.waited_ms = clean(demand.waited_ms);
        // A lane whose minimum can never fit one forward is left parked.
        if (limits.rows_per_forward != 0 && lane.min_rows > limits.rows_per_forward) continue;
        waiting_.push_back(lane);
    }
    if (limits.drain) pace_drain(demands, waiting_, prior);
    std::sort(waiting_.begin(), waiting_.end(), [](const Lane& a, const Lane& b) {
        if (a.waited_ms != b.waited_ms) return a.waited_ms > b.waited_ms;
        if (a.id != b.id) return a.id < b.id;
        return a.index < b.index;
    });

    admitted_.clear();
    std::uint32_t min_total = 0;
    for (const Lane& lane : waiting_) {
        if (limits.max_lanes != 0 && admitted_.size() >= limits.max_lanes) break;
        if (limits.rows_per_forward != 0 && lane.min_rows > limits.rows_per_forward - min_total) continue;
        min_total += lane.min_rows;
        admitted_.push_back(lane);
    }
    if (admitted_.empty()) return result_;

    while (!solver.solve(admitted_, false, result_, growth_)) {
        if (admitted_.size() == 1) {
            solver.solve(admitted_, true, result_, growth_);
            break;
        }
        admitted_.pop_back();  // shortest-waiting lane; it ages and returns first
    }
    return result_;
}

}  // namespace strix::serve
