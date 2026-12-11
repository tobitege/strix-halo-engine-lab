#pragma once
// F4 forms "eager selected decode": the first and last passes of a three-pass (scores, softmax, values) decode over a
// selected key list; the middle pass is eager_softmax.hpp. A query row has `attention_heads` heads of `head_dim`
// features; heads share KV heads in groups of attention_heads / kv_heads; `selected[slot]`, slot < count, are the token
// indices of the keys; scores / probabilities live at scores[head * maximum_selected + slot].
//
// Contract (bits depend on exactly this; host rule eager_selected_rule.hpp):
//   score_slot   one block of Threads lanes per (head, slot): flat block x = head * D + slot, where D is
//                the launch count (an upper bound for a graph replay). Lane f takes the single product
//                query(head, f) * K(f) (+0 for f >= head_dim); the products meet in the LDS halving
//                tree over Threads lanes (level h = Threads/2 .. 1, lane f < h: s[f] += s[f + h], one barrier per
//                level); lane 0 calls fail() if checks() and the root is not finite, then stores root / sqrtf(head_dim).
//   value_chain  one block per head, lane f < head_dim one feature: sum = fmaf(p_slot, V(token_slot), sum)
//                in ascending slot order from +0 (loads requested 8 slots ahead of the chain: latency only), then
//                epilogue.store(head, f, sum).
//   GatedRoundedOutput: attn = round(sum), gate = round(1 / (1 + expf(-gate(head, f)))), out = round(attn * gate)
//                stored to image[head * head_dim + f]; fail() if checks() and out is not finite.
// Policies (the only things an engine supplies; every member is called uniformly by the block):
//   Ops (operand layout of the engine, data only):
//     float query(const Geometry&, std::uint32_t head, std::uint32_t f) const;
//     K key_reader(const Geometry&, std::uint32_t kv_width, std::uint32_t token, std::uint32_t kv_head) const;
//                                                                       K(f) -> float (key feature f of that token)
//     V value_reader(const Geometry&, std::uint32_t kv_width, std::uint32_t kv_head, std::uint32_t f) const;
//                                                                       V(token) -> float (value feature f)
//     float gate(const Geometry&, std::uint32_t head, std::uint32_t f) const;           (GatedRoundedOutput only)
//   Control: the eager_softmax.hpp Control (count, checks, fail, round).
// LDS: the caller owns `scratch` (Threads floats), so each kernel keeps its LDS layout.
// Home: shared (attn_core): no model names, no layout constants; Threads is a template parameter.
#include "attn_core/eager_selected_split_plan.hpp"
#include "strix/attn/decode_kv.hpp"

#include <cstdint>

#include <hip/hip_runtime.h>

namespace strix::attn_core::eager_selected {

struct Geometry {
    std::uint32_t attention_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    __device__ __forceinline__ std::uint32_t kv_width() const { return kv_heads * head_dim; }
};

template <unsigned Threads, class Ops, class Control>
__device__ __forceinline__ void score_slot(float* scratch, const std::uint32_t* selected, std::uint32_t selected_count,
                                           std::uint32_t maximum_selected, const Geometry& g, float* scores,
                                           const Ops& ops, const Control& control) {
    static_assert(Threads >= 1U && (Threads & (Threads - 1U)) == 0U, "eager_selected: Threads must be a power of two");
    const auto launch_count = selected_count;
    if (!control.count(selected_count)) return;
    const auto flat = static_cast<std::uint32_t>(blockIdx.x);
    const auto head = flat / launch_count;
    const auto selected_slot = flat % launch_count;
    if (head >= g.attention_heads || selected_slot >= selected_count) {
        return;
    }

    const auto feature = static_cast<std::uint32_t>(threadIdx.x);
    const auto token = selected[selected_slot];
    const auto kv_head = head / (g.attention_heads / g.kv_heads);
    const auto kv_width = g.kv_width();
    const auto key_at = ops.key_reader(g, kv_width, token, kv_head);

    float product = 0.0F;
    if (feature < g.head_dim) product = ops.query(g, head, feature) * key_at(feature);
    scratch[feature] = product;
    __syncthreads();

    for (std::uint32_t stride = Threads / 2U; stride > 0; stride >>= 1U) {
        if (feature < stride) {
            scratch[feature] += scratch[feature + stride];
        }
        __syncthreads();
    }

    if (feature == 0) {
        if (control.checks() && !isfinite(scratch[0])) control.fail();
        scores[static_cast<std::uint64_t>(head) * maximum_selected + selected_slot] =
            scratch[0] / sqrtf(static_cast<float>(g.head_dim));
    }
}

template <bool PrefetchRaw = false, class Ops, class Epilogue, class Control>
__device__ __forceinline__ void value_chain(const std::uint32_t* selected, const float* scores,
                                            std::uint32_t selected_count, std::uint32_t maximum_selected,
                                            const Geometry& g, const Ops& ops, const Epilogue& epilogue,
                                            const Control& control) {
    // The chain is contracted (one fmaf per slot) whatever the translation unit's default contraction.
#pragma clang fp contract(fast)
    if (!control.count(selected_count)) return;
    const auto head = static_cast<std::uint32_t>(blockIdx.x);
    const auto feature = static_cast<std::uint32_t>(threadIdx.x);
    if (head >= g.attention_heads || feature >= g.head_dim) {
        return;
    }
    const auto kv_head = head / (g.attention_heads / g.kv_heads);
    const auto kv_width = g.kv_width();

    const auto* head_scores = scores + static_cast<std::uint64_t>(head) * maximum_selected;
    const auto value_at = ops.value_reader(g, kv_width, kv_head, feature);
    float sum = 0.0F;
    if constexpr (PrefetchRaw) {
        // Request raw codes, scales and probabilities ahead of the chain.
        // Decode each operand just before its FMA.
        struct Term {
            decltype(value_at.raw(0U)) operand;
            float probability;
        };
        namespace dk = strix::attn::decode_kv;
        dk::ordered_batches<8U>(0U, 1U, selected_count,
            [&](unsigned slot) { return Term{value_at.raw(selected[slot]), head_scores[slot]}; },
            [&](unsigned, const Term& term) {
                sum = __builtin_fmaf(term.probability, term.operand.value(), sum);
            });
    } else {
        std::uint32_t slot = 0;
        for (; slot + 8U <= selected_count; slot += 8U) {
            std::uint32_t token[8];
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) token[i] = selected[slot + i];
            float value[8], score[8];
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) { value[i] = value_at(token[i]); score[i] = head_scores[slot + i]; }
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) sum += score[i] * value[i];
        }
        for (; slot < selected_count; ++slot) {
            const float value = value_at(selected[slot]);
            sum += head_scores[slot] * value;
        }
    }
    epilogue.store(g, head, feature, sum, control);
}

// Sigmoid-gated rounded output (gated attention): Image is any indexable store of floats (image[i] = value).
template <class Image, class Ops>
struct GatedRoundedOutput {
    const Ops& ops;
    Image image;
    template <class Control>
    __device__ __forceinline__ void store(const Geometry& g, std::uint32_t head, std::uint32_t feature, float sum,
                                          const Control& control) const {
        const float attn = control.round(sum);
        const float gate = control.round(1.0F / (1.0F + expf(-ops.gate(g, head, feature))));
        image[static_cast<std::uint64_t>(head) * g.head_dim + feature] = control.round(attn * gate);
        if (control.checks() && !isfinite(control.round(attn * gate))) control.fail();
    }
};

// Score policy for wave32: lane-local 128/64/32 levels, then the 16..1 levels in the wave.
// Both score publication and split-K use this tree, with four adjacent slots per wave in split-K.
template <unsigned Slots, class Ops, class Publish>
__device__ __forceinline__ void wave_scores(const std::uint32_t* selected, unsigned first, unsigned end,
    const Geometry& g, unsigned head, const Ops& ops, const float (&query)[8], const Publish& publish) {
#pragma clang fp contract(off)
    const auto lane = threadIdx.x % SplitK::lanes;
    const auto kv_head = head / (g.attention_heads / g.kv_heads);
    float products[Slots][8];
#pragma unroll
    for (unsigned i = 0; i < Slots; ++i) {
        const auto token = selected[first + i < end ? first + i : first];
        const auto key_at = ops.key_reader(g, g.kv_width(), token, kv_head);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto feature = lane + SplitK::lanes * j;
            products[i][j] = feature < g.head_dim ? query[j] * key_at(feature) : 0.0F;
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Slots; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) products[i][j] += products[i][j + 4U];
        products[i][0] += products[i][2];
        products[i][1] += products[i][3];
        float score = products[i][0] + products[i][1];
#pragma unroll
        for (unsigned stride = 16U; stride != 0U; stride >>= 1U)
            score += __shfl_down(score, stride, 32);
        if (lane == 0U && first + i < end)
            publish(i, score / sqrtf(static_cast<float>(g.head_dim)));
    }
}

template <class Ops>
__device__ __forceinline__ void wave_query(const Geometry& g, unsigned head, const Ops& ops, float (&query)[8]) {
    const auto lane = threadIdx.x % SplitK::lanes;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        const auto feature = lane + SplitK::lanes * j;
        query[j] = feature < g.head_dim ? ops.query(g, head, feature) : 0.0F;
    }
}

template <class Ops>
__device__ __forceinline__ void split_partial(const std::uint32_t* selected, unsigned count, const Geometry& g,
    const Ops& ops, float* partials, float* statistics) {
    const unsigned head = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
    const unsigned feature = threadIdx.x, wave = feature / SplitK::lanes, lane = feature % SplitK::lanes;
    const unsigned begin = SplitK::boundary(count, splits, split);
    const unsigned end = SplitK::boundary(count, splits, split + 1U);
    const auto kv_head = head / (g.attention_heads / g.kv_heads);
    const auto value_at = ops.value_reader(g, g.kv_width(), kv_head, feature);
    float query[8];
    wave_query(g, head, ops, query);

    __shared__ float weights[SplitK::tile];
    __shared__ float carry;
    float maximum = -INFINITY, denominator = 0.0F, numerator = 0.0F;
    for (unsigned start = begin; start < end;) {
        const auto live = min(SplitK::tile, end - start);
        const auto wave_slot = wave * SplitK::slots_per_wave;
        if (wave_slot < live)
            wave_scores<SplitK::slots_per_wave>(selected, start + wave_slot, start + live, g, head, ops, query,
                [&](unsigned i, float score) { weights[wave_slot + i] = score; });
        __syncthreads();

        if (wave == 0U) {
            const float score = lane < live ? weights[lane] : -INFINITY;
            float next_max = score;
#pragma unroll
            for (int d = 16; d != 0; d >>= 1) next_max = fmaxf(next_max, __shfl_xor(next_max, d, 32));
            next_max = fmaxf(maximum, next_max);
            const float scale = split_rescale(denominator, maximum, next_max);
            const float weight = lane < live ? split_weight(score, next_max) : 0.0F;
            weights[lane] = weight;
            float sum = weight;
#pragma unroll
            for (int d = 16; d != 0; d >>= 1) sum += __shfl_xor(sum, d, 32);
            // Use one lane's total for the online state and the final record.
            denominator = split_add(scale, denominator, __shfl(sum, 0, 32));
            maximum = next_max;
            if (lane == 0U) carry = scale;
        }
        __syncthreads();

        if (feature < g.head_dim) {
            numerator *= carry;
            for (unsigned i = 0; i < live; ++i)
                numerator = split_add(weights[i], value_at(selected[start + i]), numerator);
        }
        __syncthreads();
        start += live;
    }

    const auto row = static_cast<std::uint64_t>(head) * g.head_dim;
    if (feature == 0U) {
        statistics[row + 2U * split] = maximum;
        statistics[row + 2U * split + 1U] = denominator;
    }
    if (feature < g.head_dim)
        partials[(static_cast<std::uint64_t>(head) * splits + split) * g.head_dim + feature] = numerator;
}

// Head-grouped split-K partial (GroupedSplitK in eager_selected_split_plan.hpp): the block is G waves of 32 lanes and
// owns (kv_head, split) of one row; wave w is query head kv_head * G + w (G == attention_heads / kv_heads). Per tile of
// Tile slots the block stages the K and V features of each selected token once in LDS (FP32, as the Ops readers
// return them); each wave then forms its Tile scores with the wave_scores products and tree (contract off), keeps
// (max, sum) online in FP32 like split_partial (split_rescale / split_weight / split_add, lane-parallel weights), and
// chains the numerator of lane features f = lane + 32 j in ascending slot order with one fmaf per slot.
// Writes partials[(head * splits + split) * head_dim + f] and statistics[head * stat_stride + 2 * split + {0, 1}].
template <unsigned G, unsigned Tile = GroupedSplitK::tile, class Ops>
__device__ __forceinline__ void split_partial_grouped(const std::uint32_t* selected, unsigned count, unsigned splits,
    unsigned kv_head, unsigned split, const Geometry& g, const Ops& ops, float* partials, float* statistics,
    unsigned stat_stride) {
    static_assert(G >= 1U && G <= GroupedSplitK::max_group, "eager_selected: grouped split-K needs 1..8 waves");
    static_assert(Tile >= 1U && Tile <= GroupedSplitK::lanes, "eager_selected: a tile holds at most one slot per lane");
    constexpr unsigned F = GroupedSplitK::features_per_lane, D = GroupedSplitK::max_dim;
    constexpr unsigned Threads = G * SplitK::lanes, Passes = (D + Threads - 1U) / Threads;
    __shared__ float keys[Tile][D];
    __shared__ float values[Tile][D];
    const unsigned thread = threadIdx.x, wave = thread / SplitK::lanes, lane = thread % SplitK::lanes;
    const unsigned head = kv_head * G + wave, dim = g.head_dim;
    const unsigned begin = GroupedSplitK::boundary(count, splits, split);
    const unsigned end = GroupedSplitK::boundary(count, splits, split + 1U);
    const auto kv_width = g.kv_width();
    float query[F], numerator[F];
    wave_query(g, head, ops, query);
#pragma unroll
    for (unsigned j = 0; j < F; ++j) numerator[j] = 0.0F;
    const float root = sqrtf(static_cast<float>(dim));
    float maximum = -INFINITY, denominator = 0.0F;

    for (unsigned start = begin; start < end; start += Tile) {
        const unsigned live = min(Tile, end - start);
        __syncthreads();  // the previous tile's readers are done
        // All of a pass's loads are requested before its LDS stores (latency only; same values).
#pragma unroll
        for (unsigned pass = 0; pass < Passes; ++pass) {
            const unsigned feature = thread + pass * Threads;
            float k[Tile], v[Tile];
#pragma unroll
            for (unsigned s = 0; s < Tile; ++s) {
                k[s] = 0.0F;
                v[s] = 0.0F;
                if (s < live && feature < dim) {
                    const auto token = selected[start + s];
                    k[s] = ops.key_reader(g, kv_width, token, kv_head)(feature);
                    v[s] = ops.value_reader(g, kv_width, kv_head, feature)(token);
                }
            }
#pragma unroll
            for (unsigned s = 0; s < Tile; ++s)
                if (s < live && feature < dim) {
                    keys[s][feature] = k[s];
                    values[s][feature] = v[s];
                }
        }
        __syncthreads();

        // Scores: wave_scores products and tree over the staged key rows; lane s keeps slot s.
        float score = -INFINITY;
        {
#pragma clang fp contract(off)
            for (unsigned s = 0; s < live; ++s) {
                float products[F];
#pragma unroll
                for (unsigned j = 0; j < F; ++j) {
                    const auto feature = lane + SplitK::lanes * j;
                    products[j] = feature < dim ? query[j] * keys[s][feature] : 0.0F;
                }
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) products[j] += products[j + 4U];
                products[0] += products[2];
                products[1] += products[3];
                float total = products[0] + products[1];
#pragma unroll
                for (int d = 16; d != 0; d >>= 1) total += __shfl_xor(total, d, 32);
                if (lane == s) score = total / root;
            }
        }
        float next_max = score;
#pragma unroll
        for (int d = 16; d != 0; d >>= 1) next_max = fmaxf(next_max, __shfl_xor(next_max, d, 32));
        next_max = fmaxf(maximum, next_max);
        const float scale = split_rescale(denominator, maximum, next_max);
        const float weight = lane < live ? split_weight(score, next_max) : 0.0F;
        float sum = weight;
#pragma unroll
        for (int d = 16; d != 0; d >>= 1) sum += __shfl_xor(sum, d, 32);
        denominator = split_add(scale, denominator, __shfl(sum, 0, 32));
        maximum = next_max;
#pragma unroll
        for (unsigned j = 0; j < F; ++j) numerator[j] *= scale;
        for (unsigned s = 0; s < live; ++s) {
            const float w = __shfl(weight, static_cast<int>(s), 32);
#pragma unroll
            for (unsigned j = 0; j < F; ++j) {
                const auto feature = lane + SplitK::lanes * j;
                if (feature < dim) numerator[j] = split_add(w, values[s][feature], numerator[j]);
            }
        }
    }

    if (lane == 0U) {
        statistics[static_cast<std::uint64_t>(head) * stat_stride + 2U * split] = maximum;
        statistics[static_cast<std::uint64_t>(head) * stat_stride + 2U * split + 1U] = denominator;
    }
    auto* out = partials + (static_cast<std::uint64_t>(head) * splits + split) * dim;
#pragma unroll
    for (unsigned j = 0; j < F; ++j) {
        const auto feature = lane + SplitK::lanes * j;
        if (feature < dim) out[feature] = numerator[j];
    }
}

// Merge of one head's splits by one wave (block of 32 lanes): lane s holds split s's (max, sum); the merged weight of
// split s is split_weight(max_s, max), the numerator chains splits in ascending order (split_add), then
// epilogue.store(head, f, numerator / denominator) and after(f) for f = lane + 32 k (all 32 lanes call after(),
// so wave-collective epilogues such as the dense A8 quantizer see whole 32-feature blocks).
// Statistics may alias the head's output image: every lane reads them before the barrier, stores follow it.
template <class Epilogue, class Control, class After>
__device__ __forceinline__ void split_merge_head(unsigned head, unsigned splits, const Geometry& g,
    const float* partials, const float* statistics, unsigned stat_stride, const Epilogue& epilogue,
    const Control& control, const After& after) {
    const unsigned lane = threadIdx.x % SplitK::lanes;
    const auto row = static_cast<std::uint64_t>(head) * stat_stride;
    const float local_max = lane < splits ? statistics[row + 2U * lane] : -INFINITY;
    const float local_sum = lane < splits ? statistics[row + 2U * lane + 1U] : 0.0F;
    float maximum = local_max;
#pragma unroll
    for (int d = 16; d != 0; d >>= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, d, 32));
    const float weight = lane < splits ? split_weight(local_max, maximum) : 0.0F;
    float denominator = weight * local_sum;
#pragma unroll
    for (int d = 16; d != 0; d >>= 1) denominator += __shfl_xor(denominator, d, 32);
    denominator = __shfl(denominator, 0, 32);
    __syncthreads();
    for (unsigned feature = lane; feature < g.head_dim; feature += SplitK::lanes) {
        float numerator = 0.0F;
        const auto* part = partials + static_cast<std::uint64_t>(head) * splits * g.head_dim + feature;
        for (unsigned split = 0; split < splits; ++split)
            numerator = split_add(__shfl(weight, static_cast<int>(split), 32), part[split * g.head_dim], numerator);
        epilogue.store(g, head, feature, numerator / denominator, control);
        after(feature);
    }
}

template <class Epilogue, class Control>
__device__ __forceinline__ void split_merge(unsigned splits, const Geometry& g, const float* partials,
    const float* statistics, const Epilogue& epilogue, const Control& control) {
    const unsigned head = blockIdx.x, lane = threadIdx.x;
    const auto row = static_cast<std::uint64_t>(head) * g.head_dim;
    const float local_max = lane < splits ? statistics[row + 2U * lane] : -INFINITY;
    const float local_sum = lane < splits ? statistics[row + 2U * lane + 1U] : 0.0F;
    float maximum = local_max;
#pragma unroll
    for (int d = 16; d != 0; d >>= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, d, 32));
    const float weight = lane < splits ? split_weight(local_max, maximum) : 0.0F;
    float denominator = weight * local_sum;
#pragma unroll
    for (int d = 16; d != 0; d >>= 1) denominator += __shfl_xor(denominator, d, 32);
    denominator = __shfl(denominator, 0, 32);

    // FP32 statistics occupy the beginning of each output head until all lanes have read them.
    __syncthreads();
    for (unsigned feature = lane; feature < g.head_dim; feature += SplitK::lanes) {
        float numerator = 0.0F;
        const auto* part = partials + static_cast<std::uint64_t>(head) * splits * g.head_dim + feature;
        for (unsigned split = 0; split < splits; ++split)
            numerator = split_add(__shfl(weight, static_cast<int>(split), 32), part[split * g.head_dim], numerator);
        epilogue.store(g, head, feature, numerator / denominator, control);
    }
}

// Kernels of the grouped split-K over Rows query rows of one launch (plan GroupedSplitK): the partial grid is
// (kv_head, split, row) with G waves per block, the merge grid is (head, row) with one wave per block. Views is the
// backend caller's device-copyable row descriptor: arrays selected / count / partials / statistics indexed by row,
// splits and stat_stride, the types Operands<Int8> / MergeOperands / Image and the members operands<Int8>(r, kv),
// merge_operands(r), image(r) and after<Dense>(image, g, head, r, feature) (the merge's per-feature hook). The
// numerics are split_partial_grouped and split_merge_head with the gated rounded epilogue.
template <unsigned G, bool Int8, class Views>
__global__ __launch_bounds__(G * SplitK::lanes) void split_partial_grouped_kernel(
    Views v, const std::uint16_t* kv, Geometry geometry) {
    const unsigned r = blockIdx.z;
    split_partial_grouped<G>(v.selected[r], v.count[r], v.splits, blockIdx.x, blockIdx.y, geometry,
        v.template operands<Int8>(r, kv), v.partials[r], v.statistics[r], v.stat_stride);
}

template <bool Dense, class Control, class Views>
__global__ __launch_bounds__(SplitK::lanes) void split_merge_rows_kernel(Views v, Geometry geometry) {
    const unsigned head = blockIdx.x, r = blockIdx.y;
    const typename Views::MergeOperands operands = v.merge_operands(r);
    const typename Views::Image image = v.image(r);
    const GatedRoundedOutput<typename Views::Image, typename Views::MergeOperands> epilogue{operands, image};
    split_merge_head(head, v.splits, geometry, v.partials[r], v.statistics[r], v.stat_stride, epilogue, Control{},
        [&](unsigned feature) {
            if constexpr (Dense) v.template after<Dense>(image, geometry, head, r, feature);
            else static_cast<void>(feature);
        });
}

}  // namespace strix::attn_core::eager_selected
