#pragma once
// Qwen full-attention decode on the shared prepared BF16 core: the thin HIP adapter (host part and route rules:
// include/strix/qwen35/decode_attn_core.hpp). The engine has already run dense_decode::prep<256> for the window (q in
// q_scratch [row][head][256] FP32, K / V of the window in the BF16 cache); this binds the core over that cache, then the
// shared sigmoid gate reads the gate half of q_in ([row][head][2 * 256], gate at +256).
// No kernel of its own: the core's packed decode lanes (launch_prepared_lane_attention -> packed_decode::flash, one lane per
// window row, consecutive lanes tiled; combine_lanes for split rows) over PreparedBf16Policy<256, group, false, false>,
// for slot pages the shared pointer-paged policy and lane table (attn_core/prepared_bf16_pointer_pages.hpp), then
// output_gate::apply_sigmoid (attn_core/output_gate_hip.hpp). The plain dense flash form of the core (flash_prefill) is not
// used: at Dim 256 it spills (~300 VGPRs, ~650 B scratch per lane on gfx1151), the packed decode kernel does not.
// Key split: the per-row decode partition of the lanes; with STRIX_HIP_DECODE_SPLIT_FILL (FAST / TURBO) the batch
// split planner's fill for the step's live requests (prepared_lane_split_fill), as the core's own decode lanes.
// The packed decode kernel must be on (STRIX_HIP_PACKED_DECODE_ATTENTION, default on): with it off the engine keeps
// dense_decode (available()).

#include "attn_core/hip_decode_wmma.hpp"
#include "attn_core/output_gate_hip.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_bf16_pointer_pages.hpp"
#include "strix/qwen35/decode_attn_core.hpp"

#include <cstdint>
#include <span>

namespace strix::qwen35::decode_attn_core {

template <unsigned Group>
struct Policy : attn_core::dense::PreparedBf16Policy<kDim, Group, false, false> {
    static constexpr float kScaleLog2 = 0.0625F * 1.4426950408889634F;  // 1 / sqrt(256), log2 units
    // The lane launcher never instantiates its flash_lanes fallback for this policy (or the paged one built on it):
    // at Dim 256 that body spills (~1.1 KB scratch). available() keeps the route off when packed decode is off.
    static constexpr bool kPackedDecodeOnly = true;
};
template <unsigned Group, unsigned BlockRows>
using PagedPolicy = attn_core::dense::PreparedBf16PointerPagedPolicy<Policy<Group>, BlockRows>;

// One window of `rows` consecutive positions from `first_position` (one session or one slot group).
struct Window {
    const float* q_scratch;  // prep output [row][head][256]
    const float* q_in;       // projection rows [row][head][512]: the gate at +256
    float* ctx;              // [row][head][256]
    unsigned rows, heads, kv_heads, first_position;
};

struct Resources {
    const std::uint16_t* zero_padding;  // one zero BF16 head row (256 halfs), 16-byte aligned
    unsigned* failure;
    std::span<float> workspace;         // lane split partials: kMaxWindowRows x lane_workspace_floats
    attn::HipDecodeWmma fill;           // split_fill_cus (0 = per-row rule) and live_requests of the step
};

// The core route needs the packed decode kernel (the dense flash fallback of the lane launcher spills at Dim 256).
inline bool available() { return attn_core::dense::packed_hip_decode_attention_enabled(); }

// Split-fill compute units for the FAST-class route (0 unless STRIX_HIP_DECODE_SPLIT_FILL is set; one receipt line).
inline unsigned split_fill_cus() { return attn_core::dense::packed_decode::resolve_hip_decode_split_fill(profile::Name::fast); }

inline std::size_t workspace_floats(unsigned heads) {
    return std::size_t(kMaxWindowRows) * attn_core::dense::lane_workspace_floats(heads, kDim);
}

namespace detail {

inline attn_core::dense::PreparedBf16Args base_args(const Window& w, const Resources& r, unsigned cache_slots,
                                                    const std::uint16_t* k, const std::uint16_t* v) {
    return {.queries = w.q_scratch, .output = w.ctx, .keys = k, .values = v,
            .zero_padding = r.zero_padding, .failure = r.failure, .rows = w.rows, .kv_heads = w.kv_heads,
            .first_position = w.first_position, .window = 0U, .cache_slots = cache_slots, .wrapped = false,
            .relative_bias = {}, .sinks = {},
            .fixed_chunk_keys = attn_core::dense::fixed_identity_chunk_keys(), .split_fill = 0U};
}

inline hipError_t gate(const Window& w, hipStream_t stream) {
    return attn_core::output_gate::apply_sigmoid<kDim>(
        {w.ctx, w.q_in, w.rows, w.heads, kGate.stride, kGate.offset}, stream);
}

template <class P, class Lanes>
hipError_t lanes(attn_core::dense::PreparedBf16Args base, Lanes table, const Window& w, const Resources& r,
                 hipStream_t stream) {
    namespace dense = attn_core::dense;
    static_assert(dense::packed_decode::supported<P>, "decode lanes need the packed decode body (no spilling flash_lanes)");
    if (w.rows == 0U || w.rows > kMaxWindowRows || base.cache_slots < w.first_position + w.rows)
        return hipErrorInvalidValue;
    base.split_fill = dense::prepared_lane_split_fill(r.fill, r.fill.live_requests, w.kv_heads);
    const unsigned splits = dense::sequence_lane_key_splits(w.first_position, w.rows, 0U, base.split_fill);
    const auto lane_ws = dense::lane_workspace_floats(w.kv_heads * P::Shape::group, kDim);
    if (splits > 1U && r.workspace.size() / w.rows < lane_ws) return hipErrorInvalidValue;
    const auto status = dense::launch_prepared_lane_attention<P>(base, table, w.rows, splits, stream,
                                                                 splits > 1U ? r.workspace.data() : nullptr, lane_ws,
                                                                 attn::HipDecodeWmma{}, false);
    return status != hipSuccess ? status : gate(w, stream);
}

template <unsigned Group>
hipError_t linear(const Window& w, const std::uint16_t* k, const std::uint16_t* v, unsigned cache_slots,
                  const Resources& r, hipStream_t stream) {
    return lanes<Policy<Group>>(base_args(w, r, cache_slots, k, v),
                                attn_core::dense::PreparedSequenceLaneTable{nullptr, {}}, w, r, stream);
}

template <unsigned Group, unsigned BlockRows>
hipError_t paged(const Window& w, const std::uint16_t* const* blocks, std::size_t key_plane, std::size_t value_plane,
                 unsigned cache_slots, const Resources& r, hipStream_t stream) {
    if (!blocks) return hipErrorInvalidValue;
    return lanes<PagedPolicy<Group, BlockRows>>(base_args(w, r, cache_slots, nullptr, nullptr),
                                                attn_core::dense::PreparedPointerPagedLaneTable{blocks, key_plane,
                                                                                                value_plane},
                                                w, r, stream);
}

template <class Run>
hipError_t by_group(unsigned group, Run&& run) {
    switch (group) {
    case 6U: return run.template operator()<6U>();
    case 8U: return run.template operator()<8U>();
    case 12U: return run.template operator()<12U>();
    default: return hipErrorInvalidValue;
    }
}

}  // namespace detail

// The window's cache is one linear [position][kv_head][256] plane per K and V of `cache_slots` positions.
inline hipError_t attend_linear(unsigned group, const Window& w, const std::uint16_t* k, const std::uint16_t* v,
                                unsigned cache_slots, const Resources& r, hipStream_t stream) {
    return detail::by_group(group, [&]<unsigned G>() { return detail::linear<G>(w, k, v, cache_slots, r, stream); });
}

// The window's cache is a pointer page table of BlockRows positions per page, K and V planes at element offsets.
template <unsigned BlockRows>
hipError_t attend_paged(unsigned group, const Window& w, const std::uint16_t* const* blocks, std::size_t key_plane,
                        std::size_t value_plane, unsigned cache_slots, const Resources& r, hipStream_t stream) {
    return detail::by_group(group, [&]<unsigned G>() {
        return detail::paged<G, BlockRows>(w, blocks, key_plane, value_plane, cache_slots, r, stream);
    });
}

}  // namespace strix::qwen35::decode_attn_core
