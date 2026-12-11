#pragma once
// Plan tile of the grouped BF16 tall expert projection (Home: shared, backend-neutral policy; the CUDA tall body binds it).
//
// One plan for all rows: the device CSR cuts every expert's routed rows into panels of `descriptor_rows` and the launch
// form follows the largest panel (grouped_tall::select). Incumbent: the panel is the backend's fixed rows_per_tile (128 on
// CUDA) at every width, so a 512-row verify pass (mean 32 routed rows per expert, top-8 of 128) runs 128-row CTAs whose
// M warps beyond the live rows idle. Plan mode: while the mean routed rows per expert fit kPlanRows the panel is kPlanRows
// and the existing r64 form runs (the W4A4 block-scaled path already cuts by the mean: grouped_dispatch
// block_scaled_descriptor_rows). Never below kPlanRows: the 16-row narrow form is the separate NARROW policy.
//
// Bits: none change. Every tall form stores the incumbent bits for any tile cut (grouped_tall_plan.hpp header; device
// fixture tests/moe_core/grouped_tall_cuda.cu), so the cut is a schedule trait: ids do not depend on the live width.
// PDL (plan_pdl): every tall launch waits on its predecessor at entry (the same Pdl instances the NARROW=2 mode launches).
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/grouped_tall_plan.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace strix::moe_core::grouped_plan_tile {

enum class Mode : std::uint8_t { off, plan, plan_pdl };

inline constexpr unsigned kPlanRows = 64U;
static_assert(grouped_tall::form(grouped_tall::FormId::r64_k32_s4).rows == kPlanRows, "the plan panel is the r64 form");
static_assert(kPlanRows > grouped_tall::kNarrowRows, "the plan panel never reaches the narrow window");

constexpr Mode mode_of(int value) { return value == 1 ? Mode::plan : value == 2 ? Mode::plan_pdl : Mode::off; }
constexpr bool plans(Mode mode) { return mode != Mode::off; }
constexpr bool pdl(Mode mode) { return mode == Mode::plan_pdl; }
constexpr const char* name(Mode mode) {
    return mode == Mode::plan ? "plan" : mode == Mode::plan_pdl ? "plan+pdl" : "off";
}

// ceil(rows * top_k / experts); 0 for an empty or invalid shape.
constexpr unsigned mean_rows(unsigned rows, unsigned top_k, unsigned experts) {
    if (rows == 0U || top_k == 0U || experts == 0U) return 0U;
    const std::uint64_t mean = 1U + (std::uint64_t{rows} * top_k - 1U) / experts;
    return static_cast<unsigned>(std::min<std::uint64_t>(mean, 0xffffffffU));
}

// Largest chunk whose mean routed rows per expert fit kPlanRows.
constexpr unsigned plan_rows_limit(unsigned top_k, unsigned experts) {
    return top_k == 0U ? 0U : static_cast<unsigned>(std::uint64_t{kPlanRows} * experts / top_k);
}

// Device panel height of one launch. Off, an incumbent at or below kPlanRows, a chunk of at most kPlanRows rows (its
// bound is min(rows, incumbent) already), a mean above kPlanRows, or a reserved descriptor capacity that cannot hold the
// kPlanRows bound: the incumbent.
constexpr unsigned descriptor_rows(Mode mode, unsigned rows, unsigned top_k, unsigned experts, unsigned capacity,
                                   unsigned incumbent) {
    if (!plans(mode) || incumbent <= kPlanRows || rows <= kPlanRows) return incumbent;
    const unsigned mean = mean_rows(rows, top_k, experts);
    if (mean == 0U || mean > kPlanRows) return incumbent;
    const unsigned tiles = device_grouped::tile_bound(rows, top_k, experts, kPlanRows);
    if (tiles == 0U || tiles > capacity) return incumbent;
    return kPlanRows;
}

// Descriptors one chunk launches (its capacity argument): the kPlanRows bound where the plan cut takes the chunk, else the
// incumbent bound. Depends on the chunk rows only, so a captured width keeps one launch shape.
constexpr unsigned chunk_capacity(Mode mode, unsigned rows, unsigned top_k, unsigned experts, unsigned incumbent) {
    const unsigned base = device_grouped::tile_bound(rows, top_k, experts, incumbent);
    const unsigned plan = device_grouped::tile_bound(rows, top_k, experts, kPlanRows);
    return descriptor_rows(mode, rows, top_k, experts, plan, incumbent) == kPlanRows ? plan : base;
}

// Descriptor capacity a backend reserves for chunks of up to max_rows rows: the incumbent bound, raised to the kPlanRows
// bound of the largest chunk the plan cut can take (tile_bound grows with rows).
constexpr unsigned tile_capacity(Mode mode, unsigned max_rows, unsigned top_k, unsigned experts, unsigned incumbent) {
    const unsigned base = device_grouped::tile_bound(max_rows, top_k, experts, incumbent);
    if (!plans(mode) || incumbent <= kPlanRows) return base;
    const unsigned limit = std::min(max_rows, plan_rows_limit(top_k, experts));
    if (limit <= kPlanRows) return base;
    return std::max(base, device_grouped::tile_bound(limit, top_k, experts, kPlanRows));
}

// Process default: plan. EXACT-safe by construction (header "Bits": every tall form stores the incumbent bits for any
// tile cut; device fixture tests/moe_core/grouped_tall_cuda.cu arm plan64 vs staged bitwise). 0 turns it off.
inline constexpr int kPlanDefault = 1;

// Process switch STRIX_MOE_CUDA_PLAN_TILE = 0 | 1 (default) | 2, read once; a mode other than off prints one receipt.
inline Mode process_mode() {
    static const Mode mode = [] {
        const Mode m = mode_of(envcfg::choice("STRIX_MOE_CUDA_PLAN_TILE", {"0", "1", "2"}, kPlanDefault));
        if (m != Mode::off)
            std::fprintf(stderr, "strix-moe-plan-tile/v1 mode=%s tile=%u when mean<=%u floor=%u form=%s pdl=%s bits=incumbent\n",
                         name(m), kPlanRows, kPlanRows, kPlanRows, grouped_tall::name(grouped_tall::select(kPlanRows)),
                         pdl(m) ? "tall-projections" : "off");
        return m;
    }();
    return mode;
}

// Whether this process launches the tall expert projection with a programmatic dependency: plan+pdl here, or
// STRIX_MOE_CUDA_NARROW=2 (the same predicate as the CUDA launcher, mma_tile.cuh launch). Only then do its predecessors
// (grouped_rows::gather, expert_activation::launch) take their early-release instances.
inline bool tall_pdl_process() {
    static const bool on = pdl(process_mode()) ||
                           grouped_tall::tall_pdl(grouped_tall::narrow_mode(
                               envcfg::choice("STRIX_MOE_CUDA_NARROW", {"0", "1", "2"}, grouped_tall::kNarrowDefault)));
    return on;
}

// First launch the plan cut changes: one line (rows, mean, panel).
inline void bind_receipt(unsigned rows, unsigned top_k, unsigned experts, unsigned descriptor, unsigned incumbent) {
    static bool printed = false;
    if (printed || descriptor == incumbent) return;
    printed = true;
    // form = the selected form; where it does not fit (MXFP8 codes, K % 64) the launch runs its k32 twin (twin=).
    std::fprintf(stderr, "strix-moe-plan-tile-bind/v1 rows=%u mean=%u descriptor_rows=%u incumbent=%u form=%s twin=%s\n",
                 rows, mean_rows(rows, top_k, experts), descriptor, incumbent,
                 grouped_tall::name(grouped_tall::select(descriptor)),
                 grouped_tall::name(grouped_tall::shallow_twin(grouped_tall::select(descriptor))));
}

}  // namespace strix::moe_core::grouped_plan_tile
