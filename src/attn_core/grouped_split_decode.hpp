#pragma once
// Split-K arithmetic for a GQA cache whose head shape is a compiled member of head_members::GroupedSplitDecode (the
// model descriptors). Preserves the declared score tree, value-quarter order, and tile merge of this attention form.
// The model supplies master-row addressing and epilogues.
#include "attn_core/head_shape_members.hpp"
#include "attn_core/shadow_kv_read.hpp"
#include "strix/attn/split_decode_plan.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::attn_core::split_decode::grouped {

namespace cache_shadow = strix::attn::cache_shadow;

// Body geometry of split_kernel: one wave32 holds a key at kLaneFeatures features per lane; the score butterfly reduces
// kGroup heads together; kThreads lanes sum kQuarterFeatures value features each over four key quarters.
inline constexpr unsigned kLanes = 32U, kLaneFeatures = 16U, kGroup = 4U, kThreads = 256U, kQuarterFeatures = 8U;
constexpr bool body_shape(unsigned dim, unsigned group) {
    return dim == kLanes * kLaneFeatures && group == kGroup && dim == kQuarterFeatures * (kThreads / 4U);
}
static_assert(head_members::GroupedSplitDecode::all([](head_members::HeadShape shape) {
                  return body_shape(shape.dim, shape.group);
              }),
              "every grouped split-K member matches the body geometry");
// The one membership predicate of a split-K plan (the kernel's static check and an engine's admission).
constexpr bool admits(const strix::attn::SplitDecodePlan& plan) {
    return plan.valid() && head_members::GroupedSplitDecode::contains(plan.dim, plan.group) && plan.threads == kThreads;
}

using shadow_kv::decode_raw;
using shadow_kv::fetch_raw;
using shadow_kv::RawKv;

template <class Policy, unsigned Count, cache_shadow::Form Format>
__device__ inline void load_kv(const typename Policy::Read& r, const shadow_kv::ShadowRead& m, std::uint64_t p, bool value,
                               unsigned at, float (&out)[Count], unsigned* failure) {
    if (p < m.mirrored) {
        shadow_kv::load_shadow<Count, Format>(m, p, value, at, out);
        return;
    }
    const float* row = Policy::master_row(r, p, value, failure);
    if (!row) {
#pragma unroll
        for (unsigned i = 0; i < Count; ++i)
            out[i] = 0.0F;
        return;
    }
    shadow_kv::convert_master<Count, Format>(row + at, out, failure);
}
// One block per (row, KV head, tile of absolute positions) serves four query heads that share a KV head.
// Phase 1: wave w scores keys w, w + 8, ... (lane l holds features [16l, 16l + 16) of the key and of each query;
//          lane-ordered products, then one fixed butterfly that reduces the four heads together: xor 16 splits heads
//          {0,1} / {2,3}, xor 8 splits each pair, xor 4, 2, 1 finish; lane 8h holds head h's score).
//          Phase 2: wave h forms head h's tile maximum, exponentials and denominator (lane-strided, then the wave
//          tree). Phase 3: thread t sums features [8(t mod 64), +8) of the values over keys [32(t / 64), +32) in key
//          order; the four key quarters' sums are added in quarter order.
template <class Policy, cache_shadow::Form Format>
__global__ void __launch_bounds__(Policy::plan.threads)
split_kernel(const float* queries, const typename Policy::Read* reads, const shadow_kv::ShadowRead* mirrors,
             unsigned heads_count, float* partials, unsigned* failure) {
    constexpr auto plan = Policy::plan;
    static_assert(admits(plan));
    constexpr unsigned group = plan.group, dim = plan.dim, tile_size = plan.tile, waves = plan.threads / 32U;
    constexpr unsigned partial_size = plan.partial_floats();
    const unsigned kv_count = heads_count / group, row = blockIdx.x / kv_count, kvh = blockIdx.x % kv_count;
    const unsigned tile = blockIdx.y, tiles = gridDim.y;
    const auto r = reads[row];
    const auto m = mirrors[row];
    const std::uint64_t begin = std::uint64_t(tile) * tile_size;
    if (begin > r.position)
        return; // the merge reads only the tiles of keys [0, position]
    const unsigned count = unsigned(min(begin + tile_size, r.position + 1U) - begin);
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    __shared__ float shared_values[3U * group * dim]; // quarters 1..3's value sums
    __shared__ float score[group][tile_size];
    const unsigned kv_offset = kvh * dim;
    {
        constexpr unsigned batch = 4; // keys of one wave in flight
        float query[group][16];
        const float* qrow = queries + (std::size_t(row) * heads_count + kvh * group) * dim + 16U * lane;
#pragma unroll
        for (unsigned h = 0; h < group; ++h)
#pragma unroll
            for (unsigned i = 0; i < 16; ++i)
                query[h][i] = qrow[h * dim + i];
        for (unsigned j0 = wave; j0 < count; j0 += batch * waves) {
            RawKv<16, Format> raw[batch];
#pragma unroll
            for (unsigned k = 0; k < batch; ++k) {
                const auto p = begin + j0 + k * waves;
                if (j0 + k * waves < count && p < m.mirrored)
                    raw[k] = fetch_raw<16, Format>(m, p, false, kv_offset + 16U * lane);
            }
#pragma unroll
            for (unsigned k = 0; k < batch; ++k) {
                const unsigned j = j0 + k * waves;
                if (j >= count)
                    break;
                float key[16];
                if (begin + j < m.mirrored)
                    decode_raw<16, Format>(raw[k], key);
                else
                    load_kv<Policy, 16, Format>(r, m, begin + j, false, kv_offset + 16U * lane, key, failure);
                float sum[group];
#pragma unroll
                for (unsigned h = 0; h < group; ++h) {
                    sum[h] = 0.0F;
#pragma unroll
                    for (unsigned i = 0; i < 16; ++i)
                            sum[h] = sum[h] + query[h][i] * key[i];
                }
                // Lanes with bit 4 keep heads 2, 3, the others 0, 1; then bit 3 picks one of the pair.
                const bool upper = (lane & 16U) != 0, odd = (lane & 8U) != 0;
                const float give0 = upper ? sum[0] : sum[2], give1 = upper ? sum[1] : sum[3];
                const float got0 = __shfl_xor(give0, 16, 32), got1 = __shfl_xor(give1, 16, 32);
                const float pair0 = (upper ? sum[2] : sum[0]) + got0, pair1 = (upper ? sum[3] : sum[1]) + got1;
                const float got = __shfl_xor(odd ? pair0 : pair1, 8, 32);
                float total = (odd ? pair1 : pair0) + got;
#pragma unroll
                for (int d = 4; d != 0; d >>= 1)
                    total = total + __shfl_xor(total, d, 32);
                if ((lane & 7U) == 0) {
                    Policy::finite_flag(total, failure);
                    score[(upper ? 2U : 0U) + (odd ? 1U : 0U)][j] = total;
                }
            }
        }
    }
    __syncthreads();
    float* partial = partials + (std::size_t(blockIdx.x) * tiles + tile) * partial_size;
    if (wave < group) {
        float maximum = __builtin_bit_cast(float, 0xff800000U);
        for (unsigned j = lane; j < count; j += 32U)
            maximum = score[wave][j] > maximum ? score[wave][j] : maximum;
#pragma unroll
        for (unsigned d = 16; d != 0; d >>= 1U) {
            const float other = __shfl_xor(maximum, int(d), 32);
            maximum = other > maximum ? other : maximum;
        }
        float denominator = 0.0F;
        for (unsigned j = lane; j < count; j += 32U) {
            const float e = __expf(score[wave][j] - maximum);
            score[wave][j] = e;
            denominator = denominator + e;
        }
        denominator = Policy::wave_sum(denominator);
        if (lane == 0) {
            partial[wave] = maximum;
            partial[group + wave] = denominator;
        }
    }
    __syncthreads();
    const unsigned feature = 8U * (threadIdx.x % 64U), quarter = threadIdx.x / 64U;
    const unsigned first = quarter * (tile_size / 4U), last = min(first + tile_size / 4U, count);
    float acc[group][8];
#pragma unroll
    for (unsigned h = 0; h < group; ++h)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            acc[h][i] = 0.0F;
    unsigned j = first;
    for (; j + 8U <= last && begin + j + 8U <= m.mirrored; j += 8U) {
        RawKv<8, Format> raw[8];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k)
            raw[k] = fetch_raw<8, Format>(m, begin + j + k, true, kv_offset + feature);
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            float v[8];
            decode_raw<8, Format>(raw[k], v);
#pragma unroll
            for (unsigned h = 0; h < group; ++h) {
                const float e = score[h][j + k];
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    acc[h][i] = acc[h][i] + e * v[i];
            }
        }
    }
    for (; j < last; ++j) {
        float v[8];
        load_kv<Policy, 8, Format>(r, m, begin + j, true, kv_offset + feature, v, failure);
#pragma unroll
        for (unsigned h = 0; h < group; ++h) {
            const float e = score[h][j];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                acc[h][i] = acc[h][i] + e * v[i];
        }
    }
    if (quarter != 0U)
#pragma unroll
        for (unsigned h = 0; h < group; ++h)
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                shared_values[((quarter - 1U) * group + h) * dim + feature + i] = acc[h][i];
    __syncthreads();
    if (quarter == 0U)
#pragma unroll
        for (unsigned h = 0; h < group; ++h)
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float value = acc[h][i];
#pragma unroll
                for (unsigned u = 0; u < 3; ++u)
                    value = value + shared_values[(u * group + h) * dim + feature + i];
                Policy::finite_flag(value, failure);
                partial[2U * group + h * dim + feature + i] = value;
            }
}
// Ordered merge, one block per (row, query head, 32-feature slice): M = max over the row's tiles (thread-strided,
// wave tree, waves in order), w_t = exp(m_t - M), denominator = sum w_t l_t (thread-strided in tile order, wave tree,
// waves in order). Wave w sums w_t O_t over tiles w, w + 8, ... in order (lane = feature); the eight wave sums are
// added in wave order; value = numerator / denominator. Lane l of wave 0 holds feature 32 * slice + l (A8G32 group).
template <class Policy, class Epilogue>
__global__ void __launch_bounds__(Policy::plan.threads)
merge_kernel(const typename Policy::Read* reads, unsigned heads_count, unsigned tiles, const float* partials,
             float* out, unsigned* failure, Epilogue epilogue) {
    constexpr auto plan = Policy::plan;
    constexpr unsigned group = plan.group, dim = plan.dim, tile_size = plan.tile;
    constexpr unsigned merge_threads = plan.threads, merge_waves = merge_threads / 32U;
    constexpr unsigned partial_size = plan.partial_floats();
    const unsigned rh = blockIdx.x, row = rh / heads_count, head = rh % heads_count;
    const unsigned kv_count = heads_count / group, kvh = head / group, index = head % group;
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const unsigned feature = blockIdx.y * 32U + lane;
    const auto r = reads[row];
    const unsigned used = unsigned(r.position / tile_size) + 1U;
    const float* base = partials + std::size_t(row * kv_count + kvh) * tiles * partial_size;
    __shared__ float weight[plan.max_tiles()];
    __shared__ float wave_values[merge_waves];
    __shared__ float wave_sums[merge_waves][32];
    float maximum = __builtin_bit_cast(float, 0xff800000U);
    for (unsigned t = threadIdx.x; t < used; t += merge_threads) {
        const float a = base[std::size_t(t) * partial_size + index];
        maximum = a > maximum ? a : maximum;
    }
#pragma unroll
    for (unsigned d = 16; d != 0; d >>= 1U) {
        const float other = __shfl_xor(maximum, int(d), 32);
        maximum = other > maximum ? other : maximum;
    }
    if (lane == 0)
        wave_values[wave] = maximum;
    __syncthreads();
    maximum = wave_values[0];
#pragma unroll
    for (unsigned w = 1; w < merge_waves; ++w)
        maximum = wave_values[w] > maximum ? wave_values[w] : maximum;
    __syncthreads();
    float denominator = 0.0F;
    for (unsigned t = threadIdx.x; t < used; t += merge_threads) {
        const float w = __expf(base[std::size_t(t) * partial_size + index] - maximum);
        weight[t] = w;
        denominator = denominator + w * base[std::size_t(t) * partial_size + group + index];
    }
    denominator = Policy::wave_sum(denominator);
    if (lane == 0)
        wave_values[wave] = denominator;
    __syncthreads();
    denominator = wave_values[0];
#pragma unroll
    for (unsigned w = 1; w < merge_waves; ++w)
        denominator = denominator + wave_values[w];
    const float* values = base + 2U * group + index * dim + feature;
    float numerator = 0.0F;
    unsigned t = wave;
    for (; t + 7U * merge_waves < used; t += 8U * merge_waves) {
        float o[8];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k)
            o[k] = values[std::size_t(t + k * merge_waves) * partial_size];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k)
            numerator = numerator + weight[t + k * merge_waves] * o[k];
    }
    for (; t < used; t += merge_waves)
        numerator = numerator + weight[t] * values[std::size_t(t) * partial_size];
    wave_sums[wave][lane] = numerator;
    __syncthreads();
    if (wave != 0)
        return;
    numerator = wave_sums[0][lane];
#pragma unroll
    for (unsigned w = 1; w < merge_waves; ++w)
        numerator = numerator + wave_sums[w][lane];
    const float value = numerator / denominator;
    out[std::size_t(rh) * dim + feature] = value;
    Policy::finite_flag(value, failure);
    epilogue(row, head * dim + feature, value);
}

}  // namespace strix::attn_core::split_decode::grouped
