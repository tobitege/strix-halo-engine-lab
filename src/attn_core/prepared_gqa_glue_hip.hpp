#pragma once

#include "prepared_gqa_glue_device.hpp"
#include "paged_prepared_kv.hpp"

#include "core/row_transforms.hpp"
#include "core/short_convolution.hpp"
#include "ops/norm/norm_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <span>

// HIP body of the grouped decode glue (see prepared_gqa_glue.hpp). Every stage calls the function of its separate
// launch: causal_conv::detail::convolve_channel (decode, one row), ops::norm::clip_head_lanes (the lane tree of
// clip_body), ops::norm::rmsnorm_wave_row (one wave per row of rmsnorm_wave_rows_kernel), and the
// row_transforms functors of the logits projection and of the sinks round. Only the block that owns an element runs it.
namespace strix::attn_core {
namespace glue_detail {

template <kv::Form Form>
struct PagedGlueArgs : PreparedGqaGlueArgs {
    static constexpr auto form = Form;
    attn::kv_grouped_rows::Pages pages;
};

template <class Shape>
__device__ __forceinline__ void store_prepared_head(const PreparedGqaGlueArgs& args, unsigned head,
                                                   unsigned lane, bool key) {
    if (!args.kv.keys || lane >= Shape::kHeadWidth) return;
    const auto position = args.device_position ? *args.device_position : args.position;
    if (!prepared_kv_position_valid(args.kv, position)) return;
    const auto channel = std::size_t{head} * Shape::kHeadWidth + lane;
    const auto offset = prepared_kv_offset(args.kv, Shape::kKvWidth, position);
    const auto value = (key ? args.key : args.value)[channel];
    const auto encoded = attn::cache_rows::encode(value);
    (key ? args.kv.keys : args.kv.values)[offset + channel] = encoded;
    if (args.kv.failure && !(attn::cache_rows::finite(value) && attn::cache_rows::finite(encoded)))
        atomicOr(args.kv.failure, 1U);
}

template <class Shape, kv::Form Form>
__device__ __forceinline__ void store_paged_head(const PagedGlueArgs<Form>& args, unsigned head, bool key) {
    static_assert(paged_kv::hip_packed_store(Shape::kHeadWidth));
    if (threadIdx.x >= 32U || paged_kv::failed_append(args.kv.failure)) return;
    const unsigned position = args.device_position ? *args.device_position : args.position;
    if (!prepared_kv_position_valid(args.kv, position)) return;
    constexpr attn::kv_grouped_rows::Row<Form> layout{Shape::kKvHeads, Shape::kHeadWidth};
    const attn::kv_grouped_rows::Lane lane{args.pages, position};
    auto* row = lane.write(args.kv.wrapped ? args.kv.slots : 0U, !key, layout.bytes());
    const auto* src = (key ? args.key : args.value) + std::size_t{head} * Shape::kHeadWidth;
    paged_kv::store_hip_head128<Form>({src}, layout.codes(row, head), layout.scales(row, head), args.kv.failure);
}

// The J of ops::norm::enqueue_rms_bf16_rows' wave-per-row form for a row of this width.
constexpr unsigned rms_waves(unsigned width) { return width <= 32U ? 1U : width <= 64U ? 2U : width <= 128U ? 4U : 8U; }

template <class Shape, bool Full, bool Check, class Args = PreparedGqaGlueArgs>
__global__ __launch_bounds__(PreparedGqaGluePlan<Shape>::kThreads) void prepared_gqa_glue_kernel(
    const Args args, const bool wide) {
    using Plan = PreparedGqaGluePlan<Shape>;
    static_assert(kClipLanes<Shape::kHeadWidth> == Plan::kThreads && kClipLanes<Shape::kRelativeWidth> == 32U);
    static_assert(rms_waves(Shape::kHeadWidth) <= 4U);
    constexpr bool Paged = requires { Args::form; };
    __shared__ float reductions[Plan::kThreads];
    const unsigned lane = threadIdx.x;
    const auto block = Plan::block(blockIdx.x);
    const unsigned head = block.head;
    const unsigned position = args.device_position ? *args.device_position : args.position;
    const core::ShortConvolution conv_plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
                                           Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};

    if (block.role == PreparedGqaGlueRole::query_clip) {
        clip_projected_head<Shape, false>(args, 0U, position, head, reductions, lane);
        if (lane == 0U) round_sink<Shape, Check>(args, head);
    } else if (block.role == PreparedGqaGlueRole::key_chain) {
        const core::causal_conv::Args conv{1U, args.raw_keys, args.key_convolution, Full ? args.dynamic_keys : nullptr,
                                           args.key_history, args.key};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, false, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        const ops::norm::Bf16HeadClipArgs clip{args.key, nullptr, args.key, 1U, Shape::kKvHeads, Shape::kHeadWidth,
                                               Shape::kAttentionEpsilon, Shape::kQkClip, {}};
        ops::norm::clip_head_lanes<kClipLanes<Shape::kHeadWidth>>(clip, head, 0U, reductions, lane);
        if constexpr (Paged) {
            __syncthreads();  // the packing wave reads all clipped channels
            store_paged_head<Shape>(args, head, true);
        } else {
            store_prepared_head<Shape>(args, head, lane, true);
        }
    } else if (block.role == PreparedGqaGlueRole::value_chain) {
        const core::causal_conv::Args conv{1U, args.raw_values, args.value_convolution,
                                           Full ? args.dynamic_values : nullptr, args.value_history, args.value};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, true, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        __syncthreads();  // the wave below reads the whole head, written by the other lanes
        if (lane < 32U)
            ops::norm::rmsnorm_wave_row<ops::norm::Bf16OrderedOperandsTraits, rms_waves(Shape::kHeadWidth)>(
                args.value, Shape::kHeadWidth, nullptr, typename ops::norm::Bf16OrderedOperandsTraits::ScaleFormat{},
                Shape::kHeadWidth, args.value_rms_epsilon, args.value,
                Shape::kHeadWidth, head, lane);
        if constexpr (Paged) {
            __syncthreads();
            store_paged_head<Shape>(args, head, false);
        } else if (args.kv.keys) {
            __syncthreads();  // the norm wrote the head from its first wave
            store_prepared_head<Shape>(args, head, lane, false);
        }
    } else {
        clip_projected_head<Shape, true>(args, 0U, position, head, reductions, lane);
        if (args.relative_image) {
            __syncthreads();  // the logits of this head read all its clipped features
            project_relative_head<Shape, Check>(args, head, wide);
        }
    }
}

// Multi-row prologue: the glue above over every row of a verify pass, one launch per visit instead of the eight
// separate stages (key conv, value conv, query clip, key clip, value RMS, relative clip, relative logits, sinks
// round). Grid (Plan::kBlocks, rows); blockIdx.y is the row. Rows are either host windows (PrologueBatch, the
// request groups of the call) or device lanes (PreparedGqaStepLanes, a replayed step). Every element runs the
// function of its separate launch, so the bits equal the stage-by-stage sequence of a folding backend.
inline constexpr unsigned kPrologueGroupBlock = 16U;

struct PrologueGroup {
    unsigned first_position;
    unsigned rows;
    unsigned first_row;
    float* key_history;
    float* value_history;
    float* key_tape;
    float* value_tape;
};

struct PrologueBatch {
    PrologueGroup groups[kPrologueGroupBlock];
    unsigned count;
};

struct PrologueWindow {
    unsigned first_row;
    unsigned rows;
    float* history;
    float* tape;
    bool writes;
};

__device__ __forceinline__ const PrologueGroup& prologue_group(const PrologueBatch& batch, unsigned row) {
    unsigned lo = 0U, hi = batch.count;
    while (lo + 1U < hi) {
        const unsigned mid = (lo + hi) / 2U;
        if (row < batch.groups[mid].first_row) hi = mid;
        else lo = mid;
    }
    return batch.groups[lo];
}

// The window of a lane row as convolve_lane_rows sees it: a non-writing lane convolves against zero history; a lane
// that continues a window belongs to the head lane's rows (state::lane_continues_window).
template <unsigned HistoryRows>
__device__ __forceinline__ PrologueWindow prologue_lane_window(const PreparedGqaStepLanes& step, unsigned row, bool key) {
    const auto& view = step.lanes;
    if (!state::lane_writes(view, row)) return {row, 1U, nullptr, nullptr, false};
    const state::LaneState<float> history{view, key ? step.key_history : step.value_history,
                                         key ? step.key_tape : step.value_tape};
    unsigned first = row;
    while ((history.tape.state != state::kNoLanePlane || row - first < HistoryRows) &&
           state::lane_continues_window(view, first)) --first;
    const bool owner = first == row;
    const unsigned rows = owner ? history.window_rows(first) : row - first + 1U;
    return {first, rows, owner ? history(first) : nullptr, history.tapes(first) ? history.tape_of(first) : nullptr,
            true};
}

// The lane append of a prologue row (Store): the steps of cache_rows::store_lanes_kernel for this head's channels of
// packed row `index` (skip a lane that does not write, the lane's own BF16 plane at its position and ring, encode,
// the finite flag), so the cache holds the bits the step-lane attention's store would write.
template <class Shape>
__device__ __forceinline__ void store_lane_head(const PreparedGqaStepLanes& step, const PreparedGqaCacheLanes& cache,
                                                const float* out, unsigned head, unsigned lane, unsigned index,
                                                bool key) {
    if (lane >= Shape::kHeadWidth || !state::lane_writes(step.lanes, index)) return;
    auto* const base = state::lane_plane<std::uint16_t>(step.lanes, key ? cache.keys : cache.values, index);
    const attn::cache_rows::Rows layout{Shape::kKvWidth, cache.wrapped ? cache.slots : 0U};
    const auto channel = std::size_t{head} * Shape::kHeadWidth + lane;
    const float x = out[channel];
    const auto encoded = attn::cache_rows::encode(x);
    base[attn::cache_rows::row_offset(layout, state::lane_position(step.lanes, index)) + channel] = encoded;
    if (cache.failure && !(attn::cache_rows::finite(x) && attn::cache_rows::finite(encoded)))
        atomicOr(cache.failure, 1U);
}

template <class Shape, bool Full, bool Check, bool Lanes, bool Store = false>
__global__ __launch_bounds__(PreparedGqaGluePlan<Shape>::kThreads) void prepared_gqa_prologue_kernel(
    const PreparedGqaGlueArgs args, const PrologueBatch batch, const PreparedGqaStepLanes step,
    const unsigned first_row, const bool wide, const PreparedGqaCacheLanes cache) {
    static_assert(!Store || Lanes, "the prologue stores step lanes only");
    using Plan = PreparedGqaGluePlan<Shape>;
    static_assert(kClipLanes<Shape::kHeadWidth> == Plan::kThreads && kClipLanes<Shape::kRelativeWidth> == 32U);
    static_assert(rms_waves(Shape::kHeadWidth) <= 4U);
    __shared__ float reductions[Plan::kThreads];
    const unsigned lane = threadIdx.x;
    const unsigned row = first_row + blockIdx.y;
    const auto block = Plan::block(blockIdx.x);
    const unsigned head = block.head;
    const PrologueGroup* group = nullptr;
    if constexpr (!Lanes) group = &prologue_group(batch, row);
    const auto absolute = [&](unsigned index) -> unsigned {
        if constexpr (Lanes) return state::lane_position(step.lanes, index);
        else return (args.device_position ? *args.device_position : group->first_position) + index - group->first_row;
    };

    const auto line = std::size_t{row} * Shape::kQueryHeads + head;
    if (block.role == PreparedGqaGlueRole::query_clip) {
        clip_projected_head<Shape, false>(args, row, absolute(row), head, reductions, lane);
        if (lane == 0U) round_sink<Shape, Check>(args, line);
        return;
    }
    if (block.role == PreparedGqaGlueRole::relative_chain) {
        clip_projected_head<Shape, true>(args, row, absolute(row), head, reductions, lane);
        if (args.relative_image) {
            __syncthreads();  // the logits of this head read all its clipped features
            project_relative_head<Shape, Check>(args, line, wide);
        }
        return;
    }

    const bool key = block.role == PreparedGqaGlueRole::key_chain;
    const PrologueWindow window = [&] {
        if constexpr (Lanes) return prologue_lane_window<Shape::kConvTaps - 1U>(step, row, key);
        else return PrologueWindow{group->first_row, group->rows, key ? group->key_history : group->value_history,
                                   key ? group->key_tape : group->value_tape, true};
    }();
    const unsigned local = row - window.first_row;
    // The first block of a window (per K/V head) owns the rows that read the old history and commits it once after
    // them; every later row reads only input rows and is convolved by its own block.
    constexpr unsigned history_rows = Shape::kConvTaps - 1U;
    if (local != 0U && local < history_rows) return;
    const unsigned end = local == 0U ? min(window.rows, max(history_rows, 1U)) : local + 1U;
    constexpr core::ShortConvolution conv_plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
                                               Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
    const auto offset = std::size_t{window.first_row} * Shape::kKvWidth;
    const auto* dynamic = key ? args.dynamic_keys : args.dynamic_values;
    const core::causal_conv::Args conv{window.rows, (key ? args.raw_keys : args.raw_values) + offset,
        key ? args.key_convolution : args.value_convolution,
        Full ? dynamic + std::size_t{window.first_row} * Shape::kKvHeads * Shape::kConvTaps : nullptr,
        window.history, (key ? args.key : args.value) + offset};
    const auto channel = std::size_t{head} * Shape::kHeadWidth + lane;
    using Ops = core::causal_conv::OrderedOps;

    for (unsigned j = local; j < end; ++j) {
        if (lane < Shape::kHeadWidth) {
            if (key) core::causal_conv::detail::convolve_channel<Full, false, false, true, Ops, Lanes>(
                conv_plan, conv, Shape::kHeadWidth, channel, j, window.rows);
            else core::causal_conv::detail::convolve_channel<Full, false, true, true, Ops, Lanes>(
                conv_plan, conv, Shape::kHeadWidth, channel, j, window.rows);
            if (window.tape) {
                const auto index = std::size_t{j} * Shape::kKvWidth + channel;
                window.tape[index] = core::causal_conv::detail::input_value<true>(conv.input[index]);
            }
        }
        float* const out = conv.output + std::size_t{j} * Shape::kKvWidth;
        if (key) {
            const ops::norm::Bf16HeadClipArgs clip{out, nullptr, out, 1U, Shape::kKvHeads, Shape::kHeadWidth,
                                                   Shape::kAttentionEpsilon, Shape::kQkClip, {}};
            ops::norm::clip_head_lanes<kClipLanes<Shape::kHeadWidth>>(clip, head, 0U, reductions, lane);
        } else {
            __syncthreads();  // the wave below reads the whole head, written by the other lanes
            if (lane < 32U)
                ops::norm::rmsnorm_wave_row<ops::norm::Bf16OrderedOperandsTraits, rms_waves(Shape::kHeadWidth)>(
                    out, Shape::kHeadWidth, nullptr, typename ops::norm::Bf16OrderedOperandsTraits::ScaleFormat{},
                    Shape::kHeadWidth, args.value_rms_epsilon, out, Shape::kHeadWidth, head, lane);
        }
        if constexpr (Store) {
            // A key channel is clipped by its own lane; the value norm wrote the head from its first wave.
            if (!key) __syncthreads();
            store_lane_head<Shape>(step, cache, out, head, lane, window.first_row + j, key);
        }
    }
    if (local == 0U && window.writes && lane < Shape::kHeadWidth)
        core::causal_conv::detail::commit_channel<true>(conv_plan, conv, channel);
}

// clip_head_lanes<L> of one head (L = the glue's head clip tree) from a block of Threads < L threads: thread t holds
// the virtual lanes t and t + Threads; the squares go to LDS and the L-lane halving tree of lds_halving_sum_lanes<L>
// adds them in its order (same bits). Every thread calls it (it holds barriers). In-place safe (inputs read first).
template <unsigned L, unsigned Threads>
__device__ __forceinline__ void clip_head_spread(const ops::norm::Bf16HeadClipArgs& args, unsigned group,
                                                 float* reductions) {
    static_assert(Threads * 2U >= L && Threads >= L / 2U && Threads < L);
    const unsigned t = threadIdx.x, u = t + Threads;
    const auto base = std::size_t{group} * args.width;
    const float v0 = ops::norm::clip_head_input(args, group, t, base);
    const float v1 = u < L ? ops::norm::clip_head_input(args, group, u, base) : 0.0F;
    reductions[t] = __fmul_rn(v0, v0);
    if (u < L) reductions[u] = __fmul_rn(v1, v1);
    __syncthreads();
    for (unsigned h = L / 2U; h > 0U; h >>= 1U) {
        if (t < h) reductions[t] = reductions[t] + reductions[t + h];
        __syncthreads();
    }
    const float scale = ops::norm::clip_head_factor(args, reductions[0]);
    __syncthreads();
    if (t < args.width) args.output[base + t] = ops::norm::clip_head_result(args, v0, scale, args.position.first);
    if (u < L && u < args.width) args.output[base + u] = ops::norm::clip_head_result(args, v1, scale, args.position.first);
}

template <unsigned L, unsigned Threads>
__device__ __forceinline__ void clip_head_block(const ops::norm::Bf16HeadClipArgs& args, unsigned group,
                                                float* reductions) {
    if constexpr (Threads >= L) ops::norm::clip_head_lanes<L>(args, group, 0U, reductions, threadIdx.x);
    else clip_head_spread<L, Threads>(args, group, reductions);
}

// The glue of one KV head (its Group query heads, and the K / V chain when `owner`) inside a work-group of Threads
// threads: the per-element functions of prepared_gqa_glue_kernel's roles in the same order per head, stored to the
// same places (query_out / relative_out, relative_logits, sinks, key / value, histories, cache row). Work-groups of
// one KV head may run it concurrently: the query / relative clips read the raw projections and store equal bits to
// separate outputs, the sinks round is idempotent, and only the owner (one work-group) touches the K / V state. Ends
// with the stores visible to the work-group (device fence + barrier: the flash then stages the appended row).
template <class Shape, unsigned Group, unsigned Threads>
__device__ __forceinline__ void prepared_gqa_step_prologue(const PreparedGqaGlueRedirectArgs& args, unsigned kv_head,
                                                           bool owner, bool wide) {
    static_assert(Shape::kQueryHeads == Shape::kKvHeads * Group && Threads >= 32U);
    static_assert(kClipLanes<Shape::kHeadWidth> == 128U && kClipLanes<Shape::kRelativeWidth> == 32U);
    __shared__ float reductions[128];
    const unsigned t = threadIdx.x;
    const unsigned position = args.device_position ? *args.device_position : args.position;
    const auto body = [&]<bool Full> {
        const auto scale = Full ? ops::norm::LogPositionScale{position, Shape::kPositionFloor, Shape::kPositionAlpha}
                                : ops::norm::LogPositionScale{};
        for (unsigned g = 0; g < Group; ++g) {
            const unsigned head = kv_head * Group + g;
            const ops::norm::Bf16HeadClipArgs query{args.query, args.query_gain, args.query_out, 1U,
                Shape::kQueryHeads, Shape::kHeadWidth, Shape::kAttentionEpsilon, Shape::kQkClip, scale};
            clip_head_block<128U, Threads>(query, head, reductions);
            if (t == 0U) round_sink<Shape, true>(args, head);
            const ops::norm::Bf16HeadClipArgs relative{args.relative_features, args.relative_gain, args.relative_out,
                1U, Shape::kQueryHeads, Shape::kRelativeWidth, Shape::kAttentionEpsilon, Shape::kRelativeClip, scale};
            ops::norm::clip_head_lanes<32U>(relative, head, 0U, reductions, t);
            if (args.relative_image) {
                __syncthreads();  // the logits of this head read all its clipped features
                project_relative_head<Shape, true>(args, head, wide);
            }
        }
        if (!owner) return;
        const core::ShortConvolution conv_plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
                                               Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
        const auto channel = [&](unsigned lane) { return std::size_t{kv_head} * Shape::kHeadWidth + lane; };
        const core::causal_conv::Args key_conv{1U, args.raw_keys, args.key_convolution,
                                               Full ? args.dynamic_keys : nullptr, args.key_history, args.key};
        for (unsigned lane = t; lane < Shape::kHeadWidth; lane += Threads)
            core::causal_conv::detail::convolve_channel<Full, true, false, true, core::causal_conv::OrderedOps>(
                conv_plan, key_conv, Shape::kHeadWidth, channel(lane), 0U, 1U);
        __syncthreads();  // the clip reads the whole head
        const ops::norm::Bf16HeadClipArgs key_clip{args.key, nullptr, args.key, 1U, Shape::kKvHeads,
            Shape::kHeadWidth, Shape::kAttentionEpsilon, Shape::kQkClip, {}};
        clip_head_block<128U, Threads>(key_clip, kv_head, reductions);
        __syncthreads();
        for (unsigned lane = t; lane < Shape::kHeadWidth; lane += Threads)
            store_prepared_head<Shape>(args, kv_head, lane, true);
        const core::causal_conv::Args value_conv{1U, args.raw_values, args.value_convolution,
                                                 Full ? args.dynamic_values : nullptr, args.value_history, args.value};
        for (unsigned lane = t; lane < Shape::kHeadWidth; lane += Threads)
            core::causal_conv::detail::convolve_channel<Full, true, true, true, core::causal_conv::OrderedOps>(
                conv_plan, value_conv, Shape::kHeadWidth, channel(lane), 0U, 1U);
        __syncthreads();  // the wave below reads the whole head, written by the other lanes
        if (t < 32U)
            ops::norm::rmsnorm_wave_row<ops::norm::Bf16OrderedOperandsTraits, rms_waves(Shape::kHeadWidth)>(
                args.value, Shape::kHeadWidth, nullptr, typename ops::norm::Bf16OrderedOperandsTraits::ScaleFormat{},
                Shape::kHeadWidth, args.value_rms_epsilon, args.value, Shape::kHeadWidth, kv_head, t);
        __syncthreads();  // the norm wrote the head from its first wave
        for (unsigned lane = t; lane < Shape::kHeadWidth; lane += Threads)
            store_prepared_head<Shape>(args, kv_head, lane, false);
    };
    if (args.full) body.template operator()<true>();
    else body.template operator()<false>();
    __threadfence();  // device scope: the appended row and the clipped operands, before the flash reads them
    __syncthreads();
}

}  // namespace glue_detail

template <class Shape>
hipError_t enqueue_prepared_gqa_glue(const PreparedGqaGlueArgs& args, hipStream_t stream,
                                    PreparedPagedKvDestination destination = {}) {
    using Plan = PreparedGqaGluePlan<Shape>;
    if (!args.query || !args.key || !args.value || !args.raw_keys || !args.raw_values || !args.key_convolution ||
        !args.value_convolution || !args.key_history || !args.value_history || !args.relative_features ||
        !args.sinks || !args.query_gain || !args.relative_gain || !(args.value_rms_epsilon > 0.0F) ||
        (args.full && (!args.dynamic_keys || !args.dynamic_values)) ||
        (args.relative_image && (!args.relative_logits || !args.relative_bias)))
        return hipErrorInvalidValue;
    const bool wide = args.relative_image && prepared_gqa_glue_wide<Shape>(args);
    if (destination) {
        if constexpr (paged_kv::hip_packed_store(Shape::kHeadWidth)) {
            if (!args.failure || !args.kv.failure || args.kv.slots == 0U ||
                destination.pages.block_rows != attn::kv_grouped_rows::page_rows_for(destination.form))
                return hipErrorInvalidValue;
            const auto launch_paged = [&]<kv::Form Form> {
                using Paged = glue_detail::PagedGlueArgs<Form>;
                const Paged paged{args, destination.pages};
                if (args.full)
                    glue_detail::prepared_gqa_glue_kernel<Shape, true, true, Paged>
                        <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(paged, wide);
                else
                    glue_detail::prepared_gqa_glue_kernel<Shape, false, true, Paged>
                        <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(paged, wide);
                const auto status = hipGetLastError();
                if (status == hipSuccess) paged_kv::note_hip_store<Form, paged_kv::HipStore::fused_prepare>();
                return status;
            };
            switch (destination.form) {
                case kv::Form::int8_token: return launch_paged.template operator()<kv::Form::int8_token>();
                case kv::Form::int4_g16: return launch_paged.template operator()<kv::Form::int4_g16>();
                case kv::Form::nvfp4_g16_paged: return launch_paged.template operator()<kv::Form::nvfp4_g16_paged>();
                case kv::Form::e4m3_e8m0_g32: return launch_paged.template operator()<kv::Form::e4m3_e8m0_g32>();
                default: break;
            }
        }
        return hipErrorNotSupported;
    }
    const auto launch = [&]<bool Full, bool Check> {
        glue_detail::prepared_gqa_glue_kernel<Shape, Full, Check>
            <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(args, wide);
    };
    if (args.full) {
        if (args.failure) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (args.failure) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
    return hipGetLastError();
}

// The deferred glue's grouped launch (its step route declined the prologue): the same kernel on the redirect arguments,
// the clipped query and relative features going to query_out / relative_out. Linear caches only (no paged store).
template <class Shape>
hipError_t enqueue_prepared_gqa_glue(const PreparedGqaGlueRedirectArgs& args, hipStream_t stream) {
    using Plan = PreparedGqaGluePlan<Shape>;
    if (!args.query_out || !args.relative_out || !args.query || !args.key || !args.value || !args.raw_keys ||
        !args.raw_values || !args.key_convolution || !args.value_convolution || !args.key_history ||
        !args.value_history || !args.relative_features || !args.sinks || !args.query_gain || !args.relative_gain ||
        !(args.value_rms_epsilon > 0.0F) || (args.full && (!args.dynamic_keys || !args.dynamic_values)) ||
        (args.relative_image && (!args.relative_logits || !args.relative_bias)))
        return hipErrorInvalidValue;
    const bool wide = args.relative_image && prepared_gqa_glue_wide<Shape>(args);
    const auto launch = [&]<bool Full, bool Check> {
        glue_detail::prepared_gqa_glue_kernel<Shape, Full, Check, PreparedGqaGlueRedirectArgs>
            <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(args, wide);
    };
    if (args.full) {
        if (args.failure) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (args.failure) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
    return hipGetLastError();
}

// The multi-row prologue (glue_detail::prepared_gqa_prologue_kernel) over `rows` rows of host windows (`groups`,
// in row order) or of device lanes (`lanes`). The caller's convolutions fold their rounds (RoundInput, rounded value
// store, rounded tapes); histories and tapes come from the groups or lanes, args' own history fields are unused.
// The KV cache append stays with the attention stage, except for device lanes with a bound `cache`
// (bind_prepared_gqa_hip_cache_lanes): then this launch also stores their BF16 K/V rows and the caller tells the
// step-lane attention that the store is published.
template <class Shape>
hipError_t enqueue_prepared_gqa_prologue(const PreparedGqaGlueArgs& args, unsigned rows,
                                         std::span<const PreparedGqaGroup> groups, const PreparedGqaStepLanes* lanes,
                                         hipStream_t stream, const PreparedGqaCacheLanes* cache = nullptr) {
    using namespace glue_detail;
    using Plan = PreparedGqaGluePlan<Shape>;
    if (cache && (!lanes || cache->slots == 0U || cache->pages || cache->form != kv::Form::bf16 || !cache->failure ||
                  cache->keys.state == state::kNoLanePlane || cache->values.state == state::kNoLanePlane ||
                  (cache->keys.state == cache->values.state && cache->keys.offset == cache->values.offset)))
        return hipErrorInvalidValue;
    if (rows == 0U || rows > 65535U || (lanes && lanes->lanes.lanes != rows) || (!lanes && groups.empty()) ||
        !args.query || !args.key || !args.value || !args.raw_keys || !args.raw_values || !args.key_convolution ||
        !args.value_convolution || !args.relative_features || !args.sinks || !args.query_gain ||
        !args.relative_gain || !(args.value_rms_epsilon > 0.0F) ||
        (args.full && (!args.dynamic_keys || !args.dynamic_values)) ||
        (args.relative_image && (!args.relative_logits || !args.relative_bias)))
        return hipErrorInvalidValue;
    if (args.device_position && (lanes || groups.size() != 1U)) return hipErrorInvalidValue;
    if (!lanes) {
        std::size_t total = 0U;
        for (const auto& group : groups) {
            if (!group.rows || !group.key_history || !group.value_history) return hipErrorInvalidValue;
            total += group.rows;
        }
        if (total != rows) return hipErrorInvalidValue;
    }
    const bool wide = args.relative_image && prepared_gqa_glue_wide<Shape>(args);
    const auto launch = [&]<bool Lanes>(const PrologueBatch& batch, unsigned first, unsigned count) {
        const dim3 grid(Plan::kBlocks, count);
        const auto step = lanes ? *lanes : PreparedGqaStepLanes{};
        const auto store = cache ? *cache : PreparedGqaCacheLanes{};
        const auto submit = [&]<bool Full, bool Check> {
            if constexpr (Lanes) {
                if (cache) {
                    prepared_gqa_prologue_kernel<Shape, Full, Check, true, true>
                        <<<grid, Plan::kThreads, 0, stream>>>(args, batch, step, first, wide, store);
                    return;
                }
            }
            prepared_gqa_prologue_kernel<Shape, Full, Check, Lanes>
                <<<grid, Plan::kThreads, 0, stream>>>(args, batch, step, first, wide, store);
        };
        if (args.full) {
            if (args.failure) submit.template operator()<true, true>();
            else submit.template operator()<true, false>();
        } else {
            if (args.failure) submit.template operator()<false, true>();
            else submit.template operator()<false, false>();
        }
        return hipGetLastError();
    };
    if (lanes) return launch.template operator()<true>(PrologueBatch{}, 0U, rows);
    unsigned first = 0U;
    for (std::size_t base = 0U; base < groups.size();) {
        PrologueBatch batch{};
        batch.count = static_cast<unsigned>(std::min<std::size_t>(kPrologueGroupBlock, groups.size() - base));
        unsigned end = first;
        for (unsigned i = 0U; i < batch.count; ++i) {
            const auto& group = groups[base + i];
            batch.groups[i] = {group.first_position, group.rows, end, group.key_history, group.value_history,
                               group.key_tape, group.value_tape};
            end += group.rows;
        }
        if (const auto status = launch.template operator()<false>(batch, first, end - first); status != hipSuccess)
            return status;
        first = end;
        base += batch.count;
    }
    return hipSuccess;
}

}  // namespace strix::attn_core
