#pragma once
// F9 `recur`, kind gated_delta, window form under the window-accumulate cadence of a 16-bit recurrent state
// (strix/recurrent_state_type.hpp, RecurrentStateCadence::window; STRIX_RECURRENT_STATE_ACCUM=window, TURBO, opt-in).
//
// Contract. The stored elements (BF16 or F16) are widened to FP32 once when a wave reads its state tile. Every pending
// row of the deferred commit and every row of the window then runs gated_delta_window.hpp's step in FP32 registers with
// no narrowing in between. The state is narrowed (round to nearest even, the codec of attn_core/recurrent_state.hpp)
// exactly once per commit, when the tile is stored after the pending rows; the registers then continue from those
// stored elements, so the rows of the window see the state a later load would widen. A window never stores its own rows
// (deferred commit), so a window of M rows narrows nothing between its rows.
//
// Identity. Same step, trees, lane mapping, loads and stores as the row-cadence kernels; only the per-row narrowing is
// compiled out. The stored bits depend on the commit boundaries (how many rows each commit applies), so this cadence
// has its own contract tag and never mixes with the row cadence. Routes of this cadence agree bit for bit with each
// other for the same boundaries: the single-session window, the cohort segments (1..8 rows, mapped or replayed
// control), the cohort tail, the standalone commit and the multi-span commit (gated_delta_commit_span.hpp), and the
// host model in tests/recur_gdn_state_cadence_tests.cpp.
//
// These are separate entry points: the row-cadence kernels of gated_delta_window.hpp keep their names, kernel arguments
// and machine code. An f32 state has no narrowing and never binds this header (the resolver reports row).
#include "ops/recur/gated_delta_window.hpp"

namespace strix::ops::recur::window {

inline constexpr RecurrentStateCadence kAccum = RecurrentStateCadence::window;

// Single-session window: one wave per (value head, Columns-column tile), as recurrent_kernel.
template <class B, unsigned Rows, GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
__global__ __launch_bounds__(32)
void recurrent_accum_kernel(RowSet<Rows> rows, float* state, SavedRows saved, const typename B::Control* control,
    std::uint32_t key_heads, std::uint32_t head_dim) {
    static_assert(S != RecurrentStateType::f32, "the window cadence is a 16-bit state contract");
    recurrence<B, Rows, Storage, Columns, false, false, S, false, kAccum>(rows, state, saved, control, key_heads, head_dim);
}
// Cohort segments, any count 1..8 (recurrent_anyseg_kernel's cases; the legacy 2 / 4 / 8 table is the same cases).
template <class B, GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
__global__ __launch_bounds__(32)
void recurrent_anyseg_accum_kernel(Segments<B> segments, std::uint32_t key_heads, std::uint32_t head_dim) {
    static_assert(B::max_rows == 8U && S != RecurrentStateType::f32);
    const auto& s = segments.segment[blockIdx.y];
#define STRIX_RECUR_WINDOW_ACCUM_CASE(N) case N: \
    recurrence<B, N, Storage, Columns, false, false, S, false, kAccum>(rows_prefix<N>(s.rows), s.matrix, s.saved, s.control, \
        key_heads, head_dim); break
    switch (s.count) {
    STRIX_RECUR_WINDOW_ACCUM_CASE(1); STRIX_RECUR_WINDOW_ACCUM_CASE(2); STRIX_RECUR_WINDOW_ACCUM_CASE(3);
    STRIX_RECUR_WINDOW_ACCUM_CASE(4); STRIX_RECUR_WINDOW_ACCUM_CASE(5); STRIX_RECUR_WINDOW_ACCUM_CASE(6);
    STRIX_RECUR_WINDOW_ACCUM_CASE(7); STRIX_RECUR_WINDOW_ACCUM_CASE(8);
    }
#undef STRIX_RECUR_WINDOW_ACCUM_CASE
}
// Replay-plan form of the cohort segments (recurrent_replay_kernel's control binding).
template <class B, GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
__global__ __launch_bounds__(32)
void recurrent_replay_accum_kernel(ReplaySegments<B> segments, std::uint32_t key_heads, std::uint32_t head_dim) {
    static_assert(B::max_rows == 8U && S != RecurrentStateType::f32);
    const auto& r = segments.segment[blockIdx.y];
    const auto& s = r.base;
    const typename B::Control control = replay_control(r);
#define STRIX_RECUR_WINDOW_ACCUM_CASE(N) case N: \
    recurrence<B, N, Storage, Columns, false, false, S, false, kAccum>(rows_prefix<N>(s.rows), s.matrix, s.saved, &control, \
        key_heads, head_dim); break
    switch (s.count) {
    STRIX_RECUR_WINDOW_ACCUM_CASE(1); STRIX_RECUR_WINDOW_ACCUM_CASE(2); STRIX_RECUR_WINDOW_ACCUM_CASE(3);
    STRIX_RECUR_WINDOW_ACCUM_CASE(4); STRIX_RECUR_WINDOW_ACCUM_CASE(5); STRIX_RECUR_WINDOW_ACCUM_CASE(6);
    STRIX_RECUR_WINDOW_ACCUM_CASE(7); STRIX_RECUR_WINDOW_ACCUM_CASE(8);
    }
#undef STRIX_RECUR_WINDOW_ACCUM_CASE
}
// Cohort tail (recurrent_norm_segments_kernel / recurrent_norm_replay_kernel): recurrence and gated norm of every
// session's Rows rows in one launch. The norm reads the FP32 outputs, which no cadence narrows.
template <class B, unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S>
__global__ __launch_bounds__(kTailThreads)
void recurrent_norm_segments_accum_kernel(Segments<B> segments, std::uint32_t key_heads, const void* norm_weights,
    typename B::Load::Kind norm_kind, float epsilon) {
    static_assert(S != RecurrentStateType::f32);
    const auto& s = segments.segment[blockIdx.y];
    const auto none = [](float, unsigned, std::uint64_t) {};
    if constexpr (Rows == B::max_rows)
        recurrent_norm_rows<B, Rows, Storage, S, true, kAccum>(s.rows, s.matrix, s.saved, s.control, key_heads, norm_weights,
            norm_kind, epsilon, none);
    else
        recurrent_norm_rows<B, Rows, Storage, S, false, kAccum>(rows_prefix<Rows>(s.rows), s.matrix, s.saved, s.control,
            key_heads, norm_weights, norm_kind, epsilon, none);
}
template <class B, unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S>
__global__ __launch_bounds__(kTailThreads)
void recurrent_norm_replay_accum_kernel(ReplaySegments<B> segments, std::uint32_t key_heads, const void* norm_weights,
    typename B::Load::Kind norm_kind, float epsilon) {
    static_assert(S != RecurrentStateType::f32);
    const auto& r = segments.segment[blockIdx.y];
    const auto& s = r.base;
    const typename B::Control control = replay_control(r);
    const auto none = [](float, unsigned, std::uint64_t) {};
    if constexpr (Rows == B::max_rows)
        recurrent_norm_rows<B, Rows, Storage, S, true, kAccum>(s.rows, s.matrix, s.saved, &control, key_heads, norm_weights,
            norm_kind, epsilon, none);
    else
        recurrent_norm_rows<B, Rows, Storage, S, false, kAccum>(rows_prefix<Rows>(s.rows), s.matrix, s.saved, &control,
            key_heads, norm_weights, norm_kind, epsilon, none);
}

}  // namespace strix::ops::recur::window
