#pragma once
// F9 `recur`, kind gated_delta: multi-layer, multi-span persistent commit (HIP backend body; plan and schedule in
// gated_delta_commit_plan.hpp). One launch applies the pending rows of up to kMaxSpans (layer, session) spans to their
// recurrent matrices and conv histories, where window::commit_kernel takes one launch per span.
//
// Arithmetic. Not a second body: a recurrence unit is window::recurrence_at, the tile body of commit_kernel and of
// every window kernel, bound to a site that names the unit's (value head, 8-column) tile instead of taking it from the
// launch grid; a conv unit is window::conv_history_commit, commit_kernel's conv block, for 32 channels. Same loads,
// expressions and stores per element, so each head's update is the per-layer commit's, bit for bit; the launcher's
// STRIX_GDN_COMMIT_SPANS_CHECK=1 compares both on the device. A span with no pending rows is skipped (commit_kernel
// reads its tile and stores nothing).
//
// State type and cadence. S is the stored element type. C = row narrows the registers after every pending row
// (commit_kernel); C = window narrows once on store (gated_delta_window_accum.hpp), the standalone commit of the
// window-accumulate cadence. Both are recurrence_at's own parameters.
#include "ops/recur/gated_delta_commit_plan.hpp"
#include "ops/recur/gated_delta_window.hpp"

namespace strix::ops::recur::commit_span {

namespace window = ::strix::ops::recur::window;
namespace rstate = ::strix::attn_core::rstate;
using ::strix::GdnRecurrentStorage;
using ::strix::RecurrentStateCadence;
using ::strix::RecurrentStateType;

static_assert(kColumns == window::kWindowColumns, "a recurrence unit is one window tile");

// Site of one recurrence unit (window::recurrence_at): the tile, lane and pending rows the schedule assigned.
struct SpanSite {
    std::uint32_t unit_tile, unit_lane, pending_rows, pending_slot;
    __device__ __forceinline__ std::uint32_t lane() const { return unit_lane; }
    __device__ __forceinline__ std::uint32_t tile(std::uint32_t) const { return unit_tile; }
    __device__ __forceinline__ std::uint32_t pending() const { return pending_rows; }
    __device__ __forceinline__ std::uint32_t slot() const { return pending_slot; }
};

// Launch: grid = groups(total_units, compute units) work groups of kWaves waves. `layout` carries the saved-row offsets shared by
// every span (its base is ignored; each span supplies its own).
template <class B, GdnRecurrentStorage Storage, RecurrentStateType S, RecurrentStateCadence C>
__global__ __launch_bounds__(kWaves * 32U)
void commit_spans_kernel(Table table, std::uint32_t spans, window::SavedRows layout, std::uint32_t key_heads,
    std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t conv_width) {
    using Slot = typename B::Codec::Slot;
    constexpr std::uint32_t max_rows = B::max_rows;
    // Wave-uniform values as scalars: every lane of a wave runs the same unit.
    const auto uniform = [](std::uint32_t value) {
        return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(value)));
    };
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const auto wave = uniform(static_cast<std::uint32_t>(blockIdx.x) * kWaves + static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto waves = static_cast<std::uint32_t>(gridDim.x) * kWaves;
    const Geometry g = geometry(value_heads, head_dim, conv_width);
    const std::uint32_t total = total_units(g, spans);
    for (std::uint32_t index = wave; index < total; index += waves) {
        const Unit u = unit(index, spans);
        const Span& span = table.span[u.span];
        const auto* control = reinterpret_cast<const typename B::Control*>(span.control);
        const auto pending = uniform(window::pending_rows<max_rows>(control));
        if (pending == 0U) continue;
        const auto slot = uniform(control->pending_slot & 1U);
        window::SavedRows saved = layout;
        saved.base = span.saved;
        if (u.local < g.tiles)
            window::recurrence_at<B, 0U, Storage, kColumns, false, S, false, C, SpanSite>({}, reinterpret_cast<float*>(span.state),
                saved, SpanSite{u.local, lane, pending, slot}, key_heads, head_dim);
        else
            window::conv_history_commit<B>(reinterpret_cast<Slot*>(span.conv_state), saved, pending, slot,
                (u.local - g.tiles) * kConvGroup + lane);
    }
}

}  // namespace strix::ops::recur::commit_span
