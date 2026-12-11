#pragma once

#include "attn_core/decode_plan.hpp"
#include "strix/attn/paged_step_lanes.hpp"
#include "strix/cuda_core/attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace strix::cuda::core::attn {

// The native split body serves the native-path users (strix/attn/head_shapes.hpp).
inline constexpr std::uint32_t kNativeSplitHeadDim = strix::attn::head_shapes::kNativeHeadDim;

struct DecodeInput {
    // Q is [row][head][dim], or [row][head][Q | gate] for sigmoid_interleaved.
    // K/V use the plan layout. Perform any rotary or value norm before append.
    const float* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* relative_bias = nullptr;  // [row][head][lag]
    const float* sinks = nullptr;          // [row][head]
    const float* gate = nullptr;           // separate gate for sigmoid_bf16 / sigmoid_strided
    std::uint32_t first_position = 0;
    // Optional device override, for replay. An out-of-range row leaves output
    // untouched. The caller must keep the live K/V tail valid on every launch.
    const std::uint32_t* device_position = nullptr;
    // Native split operand views. Default Q is packed (or interleaved according
    // to the plan); the default separate gate is packed independently of Q.
    cuda_core::GroupedView q_view{};
    cuda_core::GroupedView gate_view{};
    // Mapped positions and physical cache indices use the production ABI: the
    // caller guarantees they refer to resident, in-range rows. E4M3 requires
    // a device position or position map and a single non-tree cache.
    cuda_core::RowMap row_map{};
    const cuda_core::KvShadowE4m3* shadow = nullptr;
};

// Enqueue a plan made with kNativeSplitHeadDim. Output is contiguous
// [row][head][dim]. The caller owns scratch and keeps all buffers alive until
// the stream completes. Prepared MMA requires 16-byte aligned K/V planes.
cudaError_t decode(const DecodePlan& plan, const DecodeInput& input, float* output,
                   float* scratch, std::size_t scratch_floats, cudaStream_t stream);

// Position-canonical BF16 global-max decode, with packed Q and no output gate.
// RowMap may reorder rows, select independent cache planes, and remap a row's
// own key to a physical slot. The caller keeps the mapped K/V slots resident.
// An out-of-range device position leaves its output row untouched.
cudaError_t decode_position_split(const DecodePlan& plan, const DecodeInput& input, float* output,
                                  float* scratch, std::size_t scratch_floats, cudaStream_t stream);

namespace detail {

// Optional checked device replay or a by-value starting position. Mapped
// positions have their own resident-row contract.
struct PlanPosition {
    const std::uint32_t* device;
    std::uint32_t host, last_start;
};

cudaError_t decode_split(const cuda_core::AttentionDims& dims,
                         const float* q, const cuda_core::GroupedView& q_view,
                         const float* gate, const cuda_core::GroupedView& gate_view,
                         const __nv_bfloat16* k, const __nv_bfloat16* v, PlanPosition position,
                         std::uint32_t rows, float* out, float* scratch, cudaStream_t stream,
                         const cuda_core::RowMap& row_map);

cudaError_t decode_prepared(const cuda_core::AttentionDims& dims,
                            const cuda_core::PreparedBf16Flash& prepared, const float* q,
                            const __nv_bfloat16* k, const __nv_bfloat16* v, PlanPosition position,
                            std::uint32_t rows, const float* gate, float* out, cudaStream_t stream);

}  // namespace detail

}  // namespace strix::cuda::core::attn

namespace strix::cuda_core {

cudaError_t flash_prepared_kv_view(const AttentionDims& dims, const PreparedBf16Flash& prepared, const float* q,
                                  const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                                  float* out, const unsigned* failure, cudaStream_t stream, PreparedKvTail tail,
                                  bool fp8);
// Row form of a contiguous prepared K/V view: BF16, E4M3 with E8M0 group scales (kv-e4m3-e8m0-g32-token-rows-v1) or
// unit-scale E4M3 (kv-fp8-e4m3-unit-v1, FAST explicit). The bool overload is fp8 ? fp8_g32 : bf16.
enum class KvViewForm : std::uint8_t { bf16, fp8_g32, fp8_unit };
cudaError_t flash_prepared_kv_view(const AttentionDims& dims, const PreparedBf16Flash& prepared, const float* q,
                                  const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                                  float* out, const unsigned* failure, cudaStream_t stream, PreparedKvTail tail,
                                  KvViewForm form);

bool can_launch_prepared_flash_geometry(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                         const float* q, std::uint32_t first, std::uint32_t rows,
                                         float* out, FlashPipe pipe);

cudaError_t flash_prepared_paged_rows(const AttentionDims& dims, const PreparedBf16Flash& prepared, const float* q,
                                      attn::kv_grouped_rows::Pages pages, kv::Form form, std::uint32_t first,
                                      std::uint32_t rows, float* out, const unsigned* failure, cudaStream_t stream,
                                      const std::uint32_t* device_position, PreparedPagedRowSplit row_split = {});

cudaError_t flash_prepared_paged_lanes(const AttentionDims& dims, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images, const attn::PagedStepLanes& block,
                                       kv::Form form, const unsigned* failure, cudaStream_t stream,
                                       PreparedPagedRowSplit row_split = {});
cudaError_t flash_prepared_paged_lanes(const AttentionDims& dims, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images,
                                       const attn::kv_grouped_rows::LaneBlock& block, kv::Form form,
                                       const unsigned* failure, cudaStream_t stream, float* split_records = nullptr,
                                       unsigned split_grid = 1U, PreparedPagedRowSplit row_split = {});
cudaError_t flash_prepared_paged_lanes(const AttentionDims& dims, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images,
                                       const attn::kv_grouped_rows::DeviceLaneBlock& block, kv::Form form,
                                       const unsigned* failure, cudaStream_t stream, float* split_records = nullptr,
                                       unsigned split_grid = 1U, PreparedPagedRowSplit row_split = {});

}  // namespace strix::cuda_core
