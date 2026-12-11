#pragma once

#include "attn_core/paged_prepared_kv.hpp"
#include "attn_core/prepared_gqa_glue_device.hpp"
#include "core/short_convolution.hpp"
#include "common.cuh"
#include "norms/row_math.cuh"
#include "strix/attn/paged_step_lanes.hpp"

#include <algorithm>
#include <optional>
#include <span>

namespace strix::cuda_core {

namespace gqa_glue_detail {

using namespace attn_core::glue_detail;
using attn_core::PreparedGqaCacheLanes;
using attn_core::PreparedGqaGroup;
using attn_core::PreparedGqaGlueArgs;
using attn_core::PreparedGqaGlueRole;
using attn_core::PreparedGqaStepLanes;
using attn_core::PreparedKvDestination;
namespace conv = core::causal_conv;
namespace norm = ops::norm;

// Host windows travel by value so no asynchronous descriptor upload or
// scratch lifetime is introduced. Device-lane mode needs no such table.
inline constexpr unsigned kGroupBlock = 64U;

struct Group {
    PreparedGqaGroup window;
    unsigned first_row;
};

template <unsigned Extent>
struct Batch {
    Group groups[Extent];
    unsigned count;
};

struct Window {
    unsigned first_row;
    unsigned rows;
    float* history;
    float* tape;
    bool writes;
};

__device__ __forceinline__ unsigned position(const PreparedGqaGlueArgs& a, const Group& group, unsigned row) {
    return (a.device_position ? *a.device_position : group.window.first_position) + row - group.first_row;
}

template <unsigned Extent>
__device__ __forceinline__ const Group& find_group(const Batch<Extent>& batch, unsigned row) {
    unsigned lo = 0U, hi = batch.count;
    while (lo + 1U < hi) {
        const unsigned mid = (lo + hi) / 2U;
        if (row < batch.groups[mid].first_row) hi = mid;
        else lo = mid;
    }
    return batch.groups[lo];
}

template <unsigned HistoryRows>
__device__ __forceinline__ Window view_window(const PreparedGqaStepLanes& step, unsigned row, bool key) {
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

template <class Shape, bool Packed>
__device__ __forceinline__ void store_head(const float* out, unsigned head, bool key, unsigned absolute,
    const attn_core::PreparedGqaCache& cache) {
    const auto& dest = cache.destination;
    if (!dest.keys && !cache.pages) return;
    if (!attn_core::prepared_kv_position_valid(dest, absolute)) return;
    const auto ring = dest.wrapped ? dest.slots : 0U;
    if constexpr (Packed) {
        if (cache.form != kv::Form::bf16) {
            __syncthreads();  // the packing wave reads the result of all 128 channels
            if (threadIdx.x >= 32U) return;
            namespace paged = attn_core::paged_kv;
            const paged::Bf16Source source{out + std::size_t{head} * Shape::kHeadWidth};
            const attn::kv_grouped_rows::Lane lane{cache.pages, absolute};
            using Rule = attn_core::kv_pack::Nvfp4Rule;
            const auto store = [&]<kv::Form Form, Rule R = Rule::mae_v1>() {
                paged::store_fused_head<Form, false, R>(source, [&] { return lane; }, ring, !key, Shape::kKvHeads,
                                                        head, Shape::kHeadWidth, dest.failure);
            };
            switch (cache.form) {
                case kv::Form::int8_token: store.template operator()<kv::Form::int8_token>(); break;
                case kv::Form::int4_g16: store.template operator()<kv::Form::int4_g16>(); break;
                case kv::Form::nvfp4_g16_paged:
                    // The bound writer variant: reciprocal-scale (mae-v2, CUDA default) or x / s (mae-v1).
                    if (cache.writer == kv::Writer::nvfp4_recip)
                        store.template operator()<kv::Form::nvfp4_g16_paged, Rule::reciprocal_scale>();
                    else store.template operator()<kv::Form::nvfp4_g16_paged>();
                    break;
                default: break;
            }
            return;
        }
    }

    if (threadIdx.x >= Shape::kHeadWidth) return;
    const unsigned channel = head * Shape::kHeadWidth + threadIdx.x;
    const float x = out[channel];
    if (cache.pages) {
        const attn::kv_grouped_rows::Lane lane{cache.pages, absolute};
        auto* dst = reinterpret_cast<std::uint16_t*>(
            lane.write(ring, !key, Shape::kKvWidth * sizeof(std::uint16_t)));
        if (!attn_core::paged_kv::store_bf16_channel(x, dst[channel])) atomicOr(dest.failure, 1U);
    } else {
        auto* dst = key ? dest.keys : dest.values;
        const auto offset = attn_core::prepared_kv_offset(dest, Shape::kKvWidth, absolute);
        dst[offset + channel] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
    }
}

template <class Shape, bool Full, bool Lanes, bool Packed, unsigned Extent>
__global__ __launch_bounds__(256) void prepared_gqa_cuda_glue(
    const __grid_constant__ PreparedGqaGlueArgs a, const __grid_constant__ Batch<Extent> batch,
    const PreparedGqaStepLanes step, const PreparedGqaCacheLanes cache_lanes,
    unsigned first_row, bool wide, bool write_cache) {
    using Plan = attn_core::PreparedGqaGluePlan<Shape>;
    static_assert(Shape::kHeadWidth == 128U);
    // Launched with programmatic stream serialization (launch_pdl): every read of the predecessor's projections,
    // positions, histories and caches follows this wait; nothing before it touches global memory.
    (void)pdl_wait();
    __shared__ float reductions[Plan::kThreads];
    __shared__ float warp_squares[8];
    const unsigned lane = threadIdx.x;
    const unsigned row = first_row + blockIdx.y;
    const auto [role, head] = Plan::block(blockIdx.x);
    const auto* group = [&]() -> const Group* {
        if constexpr (Lanes) return nullptr;
        else return &find_group(batch, row);
    }();
    const auto absolute = [&](unsigned index) {
        if constexpr (Lanes) return state::lane_position(step.lanes, index);
        else return position(a, *group, index);
    };

    const auto line = std::size_t{row} * Shape::kQueryHeads + head;
    if (role == PreparedGqaGlueRole::query_clip) {
        clip_projected_head<Shape, false>(a, row, absolute(row), head, reductions, lane);
        if (lane == 0U) {
            if (a.failure) round_sink<Shape, true>(a, line);
            else round_sink<Shape, false>(a, line);
        }
        return;
    }
    if (role == PreparedGqaGlueRole::relative_chain) {
        clip_projected_head<Shape, true>(a, row, absolute(row), head, reductions, lane);
        if (a.relative_image) {
            __syncthreads();
            if (a.failure) project_relative_head<Shape, true>(a, line, wide);
            else project_relative_head<Shape, false>(a, line, wide);
        }
        return;
    }

    const bool key = role == PreparedGqaGlueRole::key_chain;
    const auto window = [&] {
        if constexpr (Lanes) return view_window<Shape::kConvTaps - 1U>(step, row, key);
        else return Window{group->first_row, group->window.rows,
                           key ? group->window.key_history : group->window.value_history,
                           key ? group->window.key_tape : group->window.value_tape, true};
    }();
    const unsigned local = row - window.first_row;
    // A window's first CTA per K/V head owns all rows that read the old
    // history and commits once. Interior CTAs only read immutable input rows.
    constexpr unsigned history_rows = Shape::kConvTaps - 1U;
    if (local != 0U && local < history_rows) return;
    const unsigned end = local == 0U ? min(window.rows, max(history_rows, 1U)) : local + 1U;
    constexpr core::ShortConvolution plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
        Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
    const auto offset = std::size_t{window.first_row} * Shape::kKvWidth;
    const auto* dynamic = key ? a.dynamic_keys : a.dynamic_values;
    const conv::Args operand{window.rows, (key ? a.raw_keys : a.raw_values) + offset,
        key ? a.key_convolution : a.value_convolution,
        Full ? dynamic + std::size_t{window.first_row} * Shape::kKvHeads * Shape::kConvTaps : nullptr,
        window.history, (key ? a.key : a.value) + offset};
    const auto channel = std::size_t{head} * Shape::kHeadWidth + lane;

    for (unsigned j = local; j < end; ++j) {
        if (lane < Shape::kHeadWidth) {
            using Ops = conv::OrderedOps;
            if (key) conv::detail::convolve_channel<Full, false, false, true, Ops, Lanes>(
                plan, operand, Shape::kHeadWidth, channel, j, window.rows);
            else conv::detail::convolve_channel<Full, false, true, true, Ops, Lanes>(
                plan, operand, Shape::kHeadWidth, channel, j, window.rows);
            if (window.tape) {
                const auto index = std::size_t{j} * Shape::kKvWidth + channel;
                window.tape[index] = conv::detail::input_value<true>(operand.input[index]);
            }
        }
        auto* out = operand.output + std::size_t{j} * Shape::kKvWidth;
        if (key) {
            const norm::Bf16HeadClipArgs clip{out, nullptr, out, 1U, Shape::kKvHeads, Shape::kHeadWidth,
                                             Shape::kAttentionEpsilon, Shape::kQkClip, {}};
            norm::clip_head_lanes<Plan::kThreads>(clip, head, 0U, reductions, lane);
        } else {
            // One value (or +0) per thread, with the incumbent 256-lane
            // butterfly and warp fold, epsilon, divide and BF16 store.
            const float x = lane < Shape::kHeadWidth ? out[channel] : 0.0F;
            const float normalized = cuda::core::row_math::rms_bf16_head128(x, a.value_rms_epsilon, warp_squares);
            if (lane < Shape::kHeadWidth) out[channel] = normalized;
        }
        if constexpr (Lanes) {
            if (window.writes && cache_lanes.slots != 0U) {
                const unsigned index = window.first_row + j;
                auto pages = cache_lanes.pages;
                PreparedKvDestination destination{nullptr, nullptr, cache_lanes.slots, cache_lanes.wrapped,
                                                  cache_lanes.failure};
                if (cache_lanes.table.state != state::kNoLanePlane) {
                    const attn::PagedStepLanes paged{step.lanes, cache_lanes.table, pages, 0U, step.lanes.lanes};
                    pages = paged[index].pages;
                } else {
                    destination.keys = state::lane_plane<std::uint16_t>(step.lanes, cache_lanes.keys, index);
                    destination.values = state::lane_plane<std::uint16_t>(step.lanes, cache_lanes.values, index);
                }
                store_head<Shape, Packed>(out, head, key, absolute(index),
                                          {destination, pages, cache_lanes.form, cache_lanes.writer});
            }
        } else {
            if (write_cache)
                store_head<Shape, Packed>(out, head, key, absolute(window.first_row + j), group->window.cache);
        }
    }
    if (local == 0U && window.writes && lane < Shape::kHeadWidth)
        conv::detail::commit_channel<true>(plan, operand, channel);
}

}  // namespace gqa_glue_detail

template <class Shape>
cudaError_t enqueue_prepared_gqa_glue(const attn_core::PreparedGqaGlueArgs& a, unsigned rows,
    std::span<const attn_core::PreparedGqaGroup> groups, const attn_core::PreparedGqaStepLanes* lanes,
    bool write_cache, const attn_core::PreparedGqaCacheLanes& cache_lanes, cudaStream_t stream) {
    using namespace gqa_glue_detail;
    using Plan = attn_core::PreparedGqaGluePlan<Shape>;
    if (rows == 0U || rows > 65535U || (lanes && lanes->lanes.lanes != rows) ||
        (!lanes && groups.empty())) return cudaErrorInvalidValue;
    const bool wide = a.relative_image && attn_core::prepared_gqa_glue_wide<Shape>(a);
    const auto launch = [&]<bool Lanes, unsigned Extent>(const Batch<Extent>& batch, unsigned first,
                                                        unsigned count, bool packed) {
        const dim3 grid(Plan::kBlocks, count);
        const auto step = lanes ? *lanes : PreparedGqaStepLanes{};
        const auto destination = write_cache ? cache_lanes : PreparedGqaCacheLanes{};
        cudaError_t submitted = cudaSuccess;
        const auto submit = [&]<bool Full, bool Packed>() {
            // Programmatic dependent launch: the prologue's launch overlaps the predecessor's tail; the kernel waits
            // (griddepcontrol.wait) at entry. Graph capture keeps the programmatic edge.
            submitted = launch_pdl(prepared_gqa_cuda_glue<Shape, Full, Lanes, Packed, Extent>, grid, dim3(256U), stream,
                                   a, batch, step, destination, first, wide, write_cache);
        };
        if (a.full) {
            if (packed) submit.template operator()<true, true>();
            else submit.template operator()<true, false>();
        } else {
            if (packed) submit.template operator()<false, true>();
            else submit.template operator()<false, false>();
        }
        return submitted;
    };
    if (lanes)
        return launch.template operator()<true>(Batch<1U>{}, 0U, rows,
                                                write_cache && cache_lanes.form != kv::Form::bf16);
    if (groups.size() == 1U) {
        const auto& group = groups.front();
        return launch.template operator()<false>(Batch<1U>{{{group, 0U}}, 1U}, 0U, rows,
                                                 write_cache && group.cache.form != kv::Form::bf16);
    }
    unsigned first = 0U;
    for (std::size_t base = 0U; base < groups.size();) {
        Batch<kGroupBlock> batch{};
        batch.count = static_cast<unsigned>(std::min<std::size_t>(kGroupBlock, groups.size() - base));
        unsigned end = first;
        bool packed = false;
        for (unsigned i = 0U; i < batch.count; ++i) {
            const auto& group = groups[base + i];
            batch.groups[i] = {group, end};
            packed = packed || (write_cache && group.cache.form != kv::Form::bf16);
            end += group.rows;
        }
        if (const auto status = launch.template operator()<false>(batch, first, end - first, packed);
            status != cudaSuccess) return status;
        first = end;
        base += batch.count;
    }
    return cudaSuccess;
}

template <class Shape>
std::optional<cudaError_t> try_prepared_gqa_prologue(const attn_core::PreparedGqaGlueArgs& a, unsigned rows,
    std::span<const attn_core::PreparedGqaGroup> groups, const attn_core::PreparedGqaStepLanes* lanes,
    attn_core::PreparedKvWrite* write, cudaStream_t stream) {
    if (!attn_core::prepared_gqa_prologue_enabled()) return std::nullopt;
    // The host binds a single cache destination whether its contiguous or
    // paged BF16 append ran via the old solo producer or via a separate store.
    attn_core::PreparedGqaGroup single{};
    if (write && !lanes && groups.size() == 1U) {
        single = groups.front();
        if (!single.cache) single.cache = write->prologue_cache;
        groups = {&single, 1U};
    }
    const auto cache_lanes = write ? write->prologue_lanes : attn_core::PreparedGqaCacheLanes{};
    const bool store = write && (lanes ? cache_lanes.slots != 0U :
        std::ranges::all_of(groups, [](const auto& group) { return bool(group.cache); }));
    const auto status = enqueue_prepared_gqa_glue<Shape>(a, rows, groups, lanes, store, cache_lanes, stream);
    if (status == cudaSuccess && write) {
        write->written = store;
        write->prologue_prepared = true;
    }
    return status;
}

}  // namespace strix::cuda_core
