#pragma once

// Prepared BF16 attention over the lanes of a replayed multi-request decode step (strix/state/lane_view.hpp).
//
// Same contract as append_attention_prepared_bf16_lanes (strix/cuda_core/attention.hpp): lane l is packed row
// l of the images. With the default layout and split policy, each lane's bytes are those of
// append_attention_prepared_bf16 on that row alone. A lane's position and cache addresses are read on
// the device from the lane columns and the slot directory, so one captured launch set serves every request set
// of the program width. Padding never writes K/V. Packed flash clears its output without reading the cache.
// The host admits the geometry (dims, shape, images, plane alignment, width); positions are the step builder's
// responsibility (exec::make_cohort_step refuses positions at or past the context).

#include "strix/attn/decode_plan.hpp"
#include "strix/attn/paged_step_lanes.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/state/lane_view.hpp"

#include <cstdint>
#include <span>

namespace strix::cuda_core {

// Optional FAST workspace owned by the caller and exclusive to this stream.
// Captured launches keep its address until their last replay has completed.
struct PreparedBf16StepSplit {
    std::span<float> workspace{};
    unsigned grid = 1U;
};

struct PreparedBf16StepLanes {
    state::LaneView lanes;
    state::LanePlane keys;    // this visit's BF16 key cache inside a slot
    state::LanePlane values;  // this visit's BF16 value cache inside a slot
    std::uint32_t cache_slots;   // rows of each cache (the visit layout, equal for every slot)
    std::uint32_t wrapped;       // nonzero: row = absolute position % cache_slots
    PreparedBf16StepSplit split{};
};

// Optional FAST planning inputs. Graph replays preserve the request shape
// while lane positions, slots and the order of the windows can change.
struct PreparedBf16DecodePlanning {
    attn::DecodeRequestShape requests{};
    std::span<attn::DecodeRequestTile> tiles{};
    unsigned multiprocessors = 0U;
    unsigned max_shared_bytes = 0U;
    bool plan_splits = false;
    bool one_full_window = false;
    // Optional [row][head][D] BF16 destination for a planned direct launch.
    // It may reuse the floating-point output allocation. The host receipt
    // tells the consumer which type was written.
    std::uint16_t* direct_bf16_output = nullptr;
    bool row_split = false;  // fixed per-position arithmetic, using step.split.workspace
    // Optional output gate fused into the split merge, planned (splits > 1) or row split (STRIX_CUDA_ATTN_FUSED_GATE): [row][head][D] FP32 gate
    // logits and gated destination. The merge also stores gate(attended, logits) with the bits of the separate gate
    // kernel; honoured only when that merge stores every row (the used_gate receipt tells the consumer).
    const float* gate_logits = nullptr;
    float* gated_output = nullptr;
};

[[nodiscard]] bool can_launch_prepared_bf16_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                       const PreparedBf16LaneImages& images,
                                                       const PreparedBf16StepLanes& lanes, FlashPipe pipe);
// One cache store, one flash grid and an optional finite check over the packed rows. Valid lanes
// use the one-row arithmetic by default. An admitted FAST workspace enables a split and merge.
// The optional FAST packed layout shares one matrix panel's K/V operands across positions.
// With empty planning and an explicit fixed split grid it uses the standalone split,
// whose tile and per-row shard counts are derived from the live step columns.
cudaError_t append_attention_prepared_bf16_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                      const PreparedBf16LaneImages& images,
                                                      const PreparedBf16StepLanes& lanes, cudaStream_t stream,
                                                      FlashPipe pipe = FlashPipe::pad2, unsigned* failure = nullptr,
                                                      PreparedDecodeLanes layout = PreparedDecodeLanes::legacy,
                                                      PreparedBf16DecodePlanning planning = {},
                                                      bool* used_bf16_output = nullptr, bool kv_written = false,
                                                      bool* used_gate = nullptr);

// Paged variant over the same step columns. The owner maps the live pages
// and publishes their tables on this stream before launching the program.
// Padded rows do not resolve a slot and leave a zero attention output.
cudaError_t append_attention_prepared_paged_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                        const PreparedBf16LaneImages& images,
                                                        const attn::PagedStepLanes& lanes, kv::Form form,
                                                        cudaStream_t stream, unsigned* failure,
                                                        PreparedPagedRowSplit row_split = {}, bool kv_written = false,
                                                        kv::Writer writer = kv::Writer::standard);

}  // namespace strix::cuda_core
