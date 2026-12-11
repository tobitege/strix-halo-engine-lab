#pragma once
// Small-M plan-driven expert GEMM of the shared grouped decode / verify dispatch (moeport, wave4/merge/moeport-SPEC.md 3.5).
// Home: shared, backend-neutral moe_core. The dispatch (grouped_dispatch.hpp enqueue_resident) runs a block-scaled decode
// launch through this path when the expert GEMM table (expert_gemm_select.hpp) picks a small-M body for the launch's format,
// backend and row count, the caller reserved the arena below, and the backend has the small-M bodies (CudaBackend, sm_120).
//
// Flow per launch (rows <= kMaxRows): route + CSR as before; expert tile plan (expert_tile_assignment) built on device from the routed ids
// (expert asc, assignment asc); a map pass gives each sorted row its token, and the combine its sorted rows and route weights
// (copied from the CSR, so the combine reads the same weights); plan -> descriptors -> small-M projection for gate-up and
// down; the shared combine reads the FP32 down rows (BF16 down rows + a BF16 combine are a separate change: the combine is
// shared with every grouped path, so FP32 stays here).
//
// Arena: one byte span, segments 256-byte aligned (layout below). Models only reserve it (bytes()) and pass it.
#include "moe_core/expert_activation.hpp"
#include "moe_core/expert_gemm_select.hpp"
#include "moe_core/expert_tile_plan.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "moe_core/grouped_w4a4.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::moe_core::expert_small_m {

// The small-M and mid regimes of the table (expert_tile_plan::tile_rows <= 64); larger launches keep their incumbent.
inline constexpr unsigned kMaxRows = 64U;
// Bytes reserved per MXFP8 expert descriptor (backend struct: codes, scales, expert scale).
inline constexpr std::size_t kMxExpertBytes = 32U;

// The narrowest down tile has 32 output channels. Reserve one counter per token and output tile.
inline constexpr unsigned kMinDownOutputs = 32U;
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SMALL_M_HD __host__ __device__
#else
#define STRIX_SMALL_M_HD
#endif
STRIX_SMALL_M_HD constexpr unsigned down_arrival(unsigned token, unsigned panel, unsigned panels) {
    return token * panels + panel;
}
STRIX_SMALL_M_HD constexpr bool last_down_arrival(unsigned previous, unsigned top_k) {
    return previous == top_k - 1U;
}
STRIX_SMALL_M_HD constexpr unsigned paired_gate_channel(unsigned logical, unsigned intermediate) {
    return (logical / 64U) * 32U + logical % 32U + ((logical % 64U >= 32U) ? intermediate : 0U);
}
#undef STRIX_SMALL_M_HD

constexpr std::size_t align256(std::size_t v) { return (v + 255U) / 256U * 256U; }

struct Layout {
    expert_tile_plan::Plan plan{};
    std::size_t plan_words{}, sorted{}, token_of{}, combine_rows{}, weights{}, gate_tiles{}, down_tiles{}, tile_count{},
        mx_experts{}, fp32{}, bf16{}, image{}, token_image{}, arrivals{}, bytes{};
};

// rows: the launch rows (tokens). Tile = expert_tile_plan::routed_tile_rows: 16 rows at a routed mean of <= 16 per expert,
// else tile_rows(rows) (an expert takes at most one assignment per token).
constexpr Layout layout(unsigned rows, unsigned top_k, unsigned experts, unsigned hidden, unsigned intermediate,
                        bool fused = false) {
    Layout l{};
    l.plan = expert_tile_plan::plan_for(rows, top_k, experts, expert_tile_plan::routed_tile_rows(rows, top_k, experts));
    const std::size_t padded = l.plan.rows, assignments = std::size_t{rows} * top_k;
    const std::size_t widest = 2U * intermediate > hidden ? 2U * intermediate : hidden;
    std::size_t at = 0U;
    const auto take = [&at](std::size_t bytes) { const auto here = at; at = align256(at + bytes); return here; };
    l.plan_words = take(4U * expert_tile_plan::tiles_len(l.plan));
    l.sorted = take(4U * padded);
    l.token_of = take(4U * padded);
    l.combine_rows = take(4U * assignments);
    l.weights = take(4U * padded);
    l.gate_tiles = take(sizeof(grouped_microscaled::TileRows) * l.plan.max_ctas);
    l.down_tiles = take(sizeof(grouped_microscaled::TileRows) * l.plan.max_ctas);
    l.tile_count = take(2U * sizeof(unsigned));
    l.mx_experts = take(2U * kMxExpertBytes * experts);
    l.fp32 = take(4U * padded * widest);
    l.bf16 = take(2U * padded * intermediate);
    // Inner image (padded rows x intermediate): NVFP4 image layout, or MXFP8 codes + E8M0 scales per 32.
    const std::size_t nv = grouped_w4a4::image_layout(padded, intermediate).bytes;
    const std::size_t mx = align256(padded * intermediate) + padded * intermediate / 32U;
    l.image = take(nv > mx ? nv : mx);
    // MXFP8 token image (rows x hidden); NVFP4 token rows use Workspace::nvfp4 as the incumbent block-scaled path does.
    l.token_image = take(align256(std::size_t{rows} * hidden) + std::size_t{rows} * hidden / 32U);
    l.arrivals = at;
    if (fused) take(sizeof(unsigned) * std::size_t{rows} * (hidden / kMinDownOutputs));
    l.bytes = at;
    return l;
}

// Caller reservation (bytes, 256-byte aligned base) for launches of up to min(max_rows, kMaxRows) rows.
constexpr std::size_t bytes(unsigned max_rows, unsigned top_k, unsigned experts, unsigned hidden, unsigned intermediate,
                            bool fused = false) {
    const unsigned rows = max_rows < kMaxRows ? max_rows : kMaxRows;
    if (rows == 0U) return 0U;
    const std::size_t top = layout(rows, top_k, experts, hidden, intermediate, fused).bytes;
    // Largest launch on the 16-row routed tile (routed_tile_rows): a shorter launch than `rows` may take more, shorter tiles.
    const unsigned long long fit16 = top_k == 0U ? 0ULL : 16ULL * experts / top_k;
    const unsigned r16 = fit16 < rows ? static_cast<unsigned>(fit16) : rows;
    const std::size_t routed = r16 == 0U ? 0U : layout(r16, top_k, experts, hidden, intermediate, fused).bytes;
    return top > routed ? top : routed;
}

// Form admission of the fused body (expert_gemm::Body::grouped_fused). The dispatch decides it on the host before any launch
// of the small-M path is enqueued: a declined launch runs the split small-M body of the same plan and arena, so nothing of
// the fused body has been written when the split body starts. The backend applies the same rule as a precondition and
// refuses (step error) only what passed here, which is a defect, or invalid input the split body refuses too.
//   backend     the backend has no fused body
//   combine     the configuration's combine is not the BF16-rounded FP32 combine the down epilogue runs
//   activation  not a softcapped SwiGLU with finite positive caps (the gate-up epilogue implements only that form)
//   scale_rule  NVFP4 activations under a rule other than nearest (the shared down scale is a nearest-rule row scale)
//   row_scale   NVFP4: gate_cap * up_cap / kRowScaleDiv is not a finite positive FP32 value
//   arena       the caller's arena holds the split layout but not the fused one (its per-token arrival counters)
enum class FusedDecline : std::uint8_t { none, backend, combine, activation, scale_rule, row_scale, arena };
inline constexpr std::size_t kFusedDeclines = 7U;  // FusedDecline values

struct FusedForm {
    bool backend{};
    bool bf16_combine{};
    bool mxfp8{};
    float gate_cap{}, up_cap{};  // 0: the configuration's activation is not a softcapped SwiGLU
    grouped_w4a4::ScaleRule rule{grouped_w4a4::ScaleRule::nearest};
    bool arena_fits{true};  // the arena holds layout(..., fused = true)
};

// The NVFP4 down activation's common row scale (the value the gate-up epilogue stores for every sorted row).
[[nodiscard]] inline float fused_row_scale(float gate_cap, float up_cap) {
    return (gate_cap * up_cap) / grouped_w4a4::kRowScaleDiv;
}

[[nodiscard]] inline FusedDecline fused_decline(const FusedForm& f) {
    if (!f.backend) return FusedDecline::backend;
    if (!f.bf16_combine) return FusedDecline::combine;
    if (!expert_activation::fits_form(expert_activation::Form::softcapped_swiglu, f.gate_cap, f.up_cap))
        return FusedDecline::activation;
    if (!f.mxfp8) {
        if (f.rule != grouped_w4a4::ScaleRule::nearest) return FusedDecline::scale_rule;
        const float row_scale = fused_row_scale(f.gate_cap, f.up_cap);
        if (!std::isfinite(row_scale) || row_scale <= 0.0F) return FusedDecline::row_scale;
    }
    return f.arena_fits ? FusedDecline::none : FusedDecline::arena;
}

[[nodiscard]] constexpr const char* fused_decline_reason(FusedDecline d) noexcept {
    switch (d) {
        case FusedDecline::none: return "admitted";
        case FusedDecline::backend: return "backend has no fused small-M body";
        case FusedDecline::combine: return "combine is not the BF16 row combine";
        case FusedDecline::activation: return "activation is not a softcapped SwiGLU with finite positive caps";
        case FusedDecline::scale_rule: return "NVFP4 activation scale rule is not nearest";
        case FusedDecline::row_scale: return "NVFP4 common row scale is not finite and positive";
        case FusedDecline::arena: return "small-M arena has no room for the fused arrival counters";
    }
    return "unknown";
}

// Workspace member of the dispatch. Empty arena: the path is off. layer_ready[layer] (host memory, Layers entries): the
// layer's resident matrices are admitted for the small-M body of their format (bind_block_scaled_decode).
struct Workspace {
    std::span<std::uint8_t> arena{};
    lowprec::DeviceCaps caps{};
    const bool* layer_ready{};
    unsigned max_rows{};
    bool turbo{};  // the launch runs the TURBO tier (expert_gemm::Tier::turbo); false: FAST
};

// Table selection for one launch (FAST / TURBO block-scaled decode only; EXACT never reaches the block-scaled dispatch).
[[nodiscard]] inline expert_gemm::Body selected(const Workspace& w, weight::microscaled::MatrixFormat format, unsigned layer,
                                   unsigned rows) {
    namespace gemm = expert_gemm;
    if (w.arena.empty() || !w.layer_ready || !w.layer_ready[layer] || rows == 0U || rows > w.max_rows || rows > kMaxRows)
        return gemm::Body::incumbent;
    using weight::microscaled::MatrixFormat;
    if (format != MatrixFormat::mxfp8 && format != MatrixFormat::nvfp4) return gemm::Body::incumbent;
    return gemm::select(format, w.caps, rows, w.turbo ? gemm::Tier::turbo : gemm::Tier::fast,
                        gemm::override_from_env());
}

}  // namespace strix::moe_core::expert_small_m
