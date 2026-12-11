#pragma once
// F9 `recur`, kind gated_delta: gated RMS output norm as a prologue of the output projection (host and device).
//
// The fused prefill scan applies y = RMSNorm_g(O) * sigmoid(z) in its epilogue, so it must wait for the z projection.
// This form lets the scan store the raw recurrence outputs O (a RawCore epilogue never reads z) while the z projection
// runs on a second stream, and applies the norm afterwards, immediately before the output projection reads its operand:
//
//   y[c] = O[c] * rsqrtf(sum128(O * O) / head_dim + eps) * g[c] * (1 / (1 + expf(-z[c])))        c = 0 .. 127
//
// the expression of gated_delta_window.hpp's norm (norm_kernel / recurrent_norm_rows) and of the prefill epilogues, in
// the same operation order. sum128 is the 128-leaf halving tree t[l] = t[l] + t[l + h], h = 64 .. 1.
//
// Row spans and bytes. y is one FP32 expression rounded once (to FP16 for the CORE16 operand rows), so the value handed
// from the scan to the norm must be FP32: a narrower hand-off rounds twice and changes bits. Handing over a whole call
// costs, per channel and row, one FP32 store and one FP32 load that the fused epilogue does not have (+8 B; a
// 2048 x 4096 call is 33.5 MB of raw O, far beyond any cache). The route therefore never hands over a whole call: the
// scan runs in spans of whole chunks (span_plan) and every span writes its raw O into ONE scratch of span_rows rows
// that the norm of that span reads back before the next span overwrites it. Per channel and row the route moves
//   scan:  +4 B store of raw O into the scratch        (fused: 0; the same scratch lines every span)
//   norm:  +4 B load of raw O from the scratch         (fused: 0)
//          2 B load of z, 2 B store of the FP16 operand, or 4 B store of an FP32 tail row    (fused: the same bytes)
// plus, per span after the first, one store and one load of the recurrent state (the scan launch boundary).
// The scratch is the only memory the fused route does not touch. Its size is the operator's declaration
// (STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES; no size is compiled in and none is derived from a device name). Whether those
// +8 B stay in a cache or reach memory depends on that declaration against the device's cache and on what runs beside
// it (the scan's own operands and the z projection share that cache): 0 B of extra memory traffic is the lower bound,
// +8 B per channel and row (the whole-call figure) the upper bound, and only a device counter decides between them.
//
// 4-lane form. A (row, head) pair is owned by 4 adjacent lanes; lane p holds the 32 channels 32 s + 8 p + i
// (s = 0..3 the K32 stage, i = 0..7), i.e. per stage the four lanes read 32 contiguous channels. The tree becomes
//   h = 64, 32   in lane:      a[i] = (q[0][i] + q[2][i]) + (q[1][i] + q[3][i])            q = O * O
//   h = 16        cross lane:   a[i] = a[i] @ lane p        + a[i] @ lane p ^ 2             (lower lane first)
//   h = 8         cross lane:   a[i] = a[i] @ lane p        + a[i] @ lane p ^ 1             (lower lane first)
//   h = 4, 2, 1   in lane:      a[i] = a[i] + a[i + h]
// Two exchange strides (2, then 1) of the lane's eight partial sums, no shared-memory barrier; afterwards all four
// lanes hold the root. Every add has the operands of the halving tree in the same order, so the sum, and with it y,
// is the serial norm's bit for bit (tests/recur_gdn_out_prologue_tests.cpp; device: STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK).
//
// Ops (the exchange policy): V (a lane value: float on the device, the 4 lanes of a group on the host), add(a, b) (one
// IEEE add, hidden from contraction on the device), pair<D>(v) (lane p: v@p + v@(p^D) with the lower lane's operand
// first).
#include <cmath>  // expf
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_PROLOGUE_HD __host__ __device__
#define STRIX_GDN_PROLOGUE_FHD __host__ __device__ __forceinline__
#else
#define STRIX_GDN_PROLOGUE_HD
#define STRIX_GDN_PROLOGUE_FHD inline
#endif

namespace strix::ops::recur::out_prologue {

inline constexpr std::uint32_t kHeadDim = 128U;     // channels of one value head (one K128 stage of the projection)
inline constexpr std::uint32_t kLanes = 4U;         // lanes per (row, head)
inline constexpr std::uint32_t kStages = 4U;        // K32 stages of a head
inline constexpr std::uint32_t kStageValues = 8U;   // channels per lane and stage
inline constexpr std::uint32_t kStripRows = 64U;    // rows of one work group (64 x 4 lanes = 8 waves)
static_assert(kLanes * kStages * kStageValues == kHeadDim);

// Channel of lane `part`, stage `stage`, value `i`.
STRIX_GDN_PROLOGUE_HD constexpr std::uint32_t channel(std::uint32_t stage, std::uint32_t part, std::uint32_t i) {
    return 32U * stage + kStageValues * part + i;
}
// Raster of one span: consecutive work groups take every head of one 64-row strip, then the next strip, the order the
// scan stored the span's rows in.
constexpr std::uint32_t strips(std::uint32_t rows) { return rows / kStripRows + (rows % kStripRows != 0U); }
constexpr std::uint32_t blocks(std::uint32_t rows, std::uint32_t value_heads) { return strips(rows) * value_heads; }
struct Block { std::uint32_t first_row, head; };
STRIX_GDN_PROLOGUE_HD constexpr Block block(std::uint32_t index, std::uint32_t value_heads) {
    return {index / value_heads * kStripRows, index % value_heads};
}

// Span plan of one call of `count` rows. budget_bytes is the declared size of the raw-O scratch, value_width the FP32
// values of one row (value_heads x 128), chunk_rows the scan's chunk (its launch boundary: a span is whole chunks, so
// every span is an aligned call split of the scan). span_rows = 0: refused (not one chunk of rows fits the budget).
struct SpanPlan {
    std::uint32_t span_rows = 0;  // rows of every span but the last (a multiple of chunk_rows)
    std::uint32_t spans = 0;      // scan + norm launch pairs of the call
    constexpr bool admitted() const { return span_rows != 0U; }
};
constexpr std::uint64_t raw_row_bytes(std::uint32_t value_width) { return std::uint64_t{value_width} * sizeof(float); }
constexpr SpanPlan span_plan(std::uint64_t budget_bytes, std::uint32_t count, std::uint32_t value_width, std::uint32_t chunk_rows) {
    if (count == 0U || value_width == 0U || chunk_rows == 0U) return {};
    const std::uint64_t chunks_fit = budget_bytes / (raw_row_bytes(value_width) * chunk_rows);
    if (chunks_fit == 0U) return {};
    const std::uint64_t chunks = (std::uint64_t{count} + chunk_rows - 1U) / chunk_rows;
    const std::uint64_t span_chunks = chunks_fit < chunks ? chunks_fit : chunks;
    return {static_cast<std::uint32_t>(span_chunks * chunk_rows), static_cast<std::uint32_t>((chunks + span_chunks - 1U) / span_chunks)};
}
// Rows of span `index` (the last span takes the remainder) and its first row.
constexpr std::uint32_t span_first(const SpanPlan& plan, std::uint32_t index) { return index * plan.span_rows; }
constexpr std::uint32_t span_count(const SpanPlan& plan, std::uint32_t index, std::uint32_t count) {
    const std::uint32_t first = span_first(plan, index);
    return first >= count ? 0U : count - first < plan.span_rows ? count - first : plan.span_rows;
}
// The route's byte accounting against the fused epilogue, for one call (the header's table as numbers).
struct SpanBytes {
    std::uint64_t scratch = 0;        // raw-O scratch: the only buffer the fused route does not touch
    std::uint64_t raw_store_load = 0; // FP32 store + load of raw O through that scratch (cache or memory: see header)
    std::uint64_t state_reload = 0;   // recurrent state stored and loaded again at the span boundaries
};
constexpr SpanBytes span_bytes(const SpanPlan& plan, std::uint32_t count, std::uint32_t value_width, std::uint64_t state_bytes) {
    if (!plan.admitted()) return {};
    return {plan.span_rows * raw_row_bytes(value_width), 2U * std::uint64_t{count} * raw_row_bytes(value_width),
        2U * (std::uint64_t{plan.spans} - 1U) * state_bytes};
}

// Sum of squares of one head in the 4-lane form: square[s][i] are the lane's O * O values. Returns the root in
// every lane of the group.
template <class Ops>
STRIX_GDN_PROLOGUE_FHD typename Ops::V sum128_lane4(const Ops& ops, typename Ops::V (&square)[kStages][kStageValues]) {
    typename Ops::V a[kStageValues];
    for (std::uint32_t i = 0; i < kStageValues; ++i)
        a[i] = ops.add(ops.add(square[0][i], square[2][i]), ops.add(square[1][i], square[3][i]));
    for (std::uint32_t i = 0; i < kStageValues; ++i) a[i] = ops.template pair<2U>(a[i]);
    for (std::uint32_t i = 0; i < kStageValues; ++i) a[i] = ops.template pair<1U>(a[i]);
    for (std::uint32_t h = kStageValues / 2U; h > 0U; h >>= 1U)
        for (std::uint32_t i = 0; i < h; ++i) a[i] = ops.add(a[i], a[i + h]);
    return a[0];
}

}  // namespace strix::ops::recur::out_prologue

#if defined(__HIPCC__)
#include "attn_core/recurrent_state.hpp"
#include "ops/recur/gated_delta_window.hpp"
#include "strix/hip_wave32_dpp.hpp"

namespace strix::ops::recur::out_prologue {

// Device exchange policy: one float per lane; lanes 4 r .. 4 r + 3 of a wave form the group of row r.
struct WaveOps {
    using V = float;
    std::uint32_t part;  // lane index inside its group of four
    __device__ __forceinline__ float add(float lower, float upper) const { return ::strix::ops::recur::window::add(lower, upper); }
    template <unsigned D> __device__ __forceinline__ float pair(float value) const {
        const float peer = ::strix::hip_wave32_dpp::xor32<D>(value);
        return (part & D) != 0U ? add(peer, value) : add(value, peer);
    }
};

// Operand rows of one span (every pointer at the span's first row). raw: the scan's FP32 O rows in the span scratch.
// core: FP32 operand rows, written for rows >= core16_rows. z16: the z projection's BF16 rows. core16: FP16 operand
// rows of the output projection for rows < core16_rows (nullptr: every row to core).
struct Rows {
    const float* raw;
    std::uint64_t raw_stride;         // floats between consecutive rows of the scratch
    float* core;
    std::uint64_t core_stride;        // floats between consecutive rows
    const std::uint16_t* z16;
    std::uint64_t z_stride;           // BF16 words between consecutive rows
    _Float16* core16;
    std::uint32_t core16_pitch;       // FP16 words between consecutive rows
    std::uint32_t core16_rows;        // rows of this span below the CORE16 boundary
    unsigned* core16_overflow;        // finite values beyond the FP16 range: one count per aligned group of 8
};

// Launch: grid blocks(count, value_heads), 256 threads (64 rows x 4 lanes). Thread t owns lane t % 4 of row
// first_row + t / 4. Rows past the end leave whole lane groups idle.
template <class Load>
__global__ __launch_bounds__(kStripRows * kLanes)
void gated_norm_pack_kernel(Rows rows, std::uint32_t count, std::uint32_t value_heads, const void* norm_weights,
    typename Load::Kind norm_kind, float epsilon) {
    const auto thread = static_cast<std::uint32_t>(threadIdx.x);
    const Block where = block(static_cast<std::uint32_t>(blockIdx.x), value_heads);
    const std::uint64_t row = static_cast<std::uint64_t>(where.first_row) + thread / kLanes;
    if (row >= count) return;
    const WaveOps ops{thread % kLanes};
    const std::uint64_t head_base = static_cast<std::uint64_t>(where.head) * kHeadDim;
    const float* const raw = rows.raw + row * rows.raw_stride + head_base;
    float value[kStages][kStageValues], square[kStages][kStageValues];
#pragma unroll
    for (std::uint32_t stage = 0; stage < kStages; ++stage)
#pragma unroll
        for (std::uint32_t i = 0; i < kStageValues; ++i) {
            value[stage][i] = raw[channel(stage, ops.part, i)];
            square[stage][i] = value[stage][i] * value[stage][i];
        }
    const float inv = rsqrtf(sum128_lane4(ops, square) / static_cast<float>(kHeadDim) + epsilon);
    const std::uint16_t* const z = rows.z16 + row * rows.z_stride + head_base;
    const bool half = rows.core16 != nullptr && row < rows.core16_rows;
    _Float16* const out16 = rows.core16 + row * rows.core16_pitch + head_base;
    float* const out32 = rows.core + row * rows.core_stride + head_base;
#pragma unroll
    for (std::uint32_t stage = 0; stage < kStages; ++stage) {
        bool beyond = false;
#pragma unroll
        for (std::uint32_t i = 0; i < kStageValues; ++i) {
            const auto c = channel(stage, ops.part, i);
            const float gate_value = 1.0F / (1.0F + expf(-::strix::attn_core::rstate::f32_from_bf16(z[c])));
            const float result = value[stage][i] * inv * Load::load(norm_weights, norm_kind, c) * gate_value;
            if (half) {
                out16[c] = static_cast<_Float16>(result);
                beyond = beyond || (isfinite(result) && !(fabsf(result) <= 65504.0F));
            } else out32[c] = result;
        }
        if (beyond) atomicAdd(rows.core16_overflow, 1U);
    }
}

}  // namespace strix::ops::recur::out_prologue
#endif

#undef STRIX_GDN_PROLOGUE_HD
#undef STRIX_GDN_PROLOGUE_FHD
