#pragma once

// Block-diffusion drafter (the DFlash family): the per-element row functors of the device forward (grouped two-tap
// convolution, embedding rows, residual, canonical top-k of the target logits, selector edge scores and greedy path).
// Home: shared (strix::spec::dflash::row_ops), host + device: the device forward (spec/dflash_resident.hpp) launches them
// through core::pointwise::elements, the host test (tests/spec_dflash_rows_tests.cpp) runs the same bodies on the CPU
// against the host reference's order.

#include "dflash_math.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/spec/draft/pick_confidence.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/token_sampling_device.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DFLASH_HD __host__ __device__
#else
#define STRIX_DFLASH_HD
#endif

namespace strix::spec::dflash::row_ops {

inline constexpr unsigned kMaxTopK = resident_draft_max_support;
inline constexpr unsigned kTopChunks = 1024U;  // first top-k stage: interleaved chunks per row (coalesced reads)

STRIX_DFLASH_HD inline float negative_infinity() {
    return weight::scalar_float::u2f(0xff800000U);
}

STRIX_DFLASH_HD inline bool finite(float value) {
    return value - value == 0.0F;
}

STRIX_DFLASH_HD inline void reject(unsigned* failure) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicOr(failure, 1U);
#else
    *failure |= 1U;
#endif
}

struct WidenGraphTaps {
    const exec::DraftGraphInput* input;
    float* output;
    unsigned width;
    unsigned* failure;
    [[nodiscard]] static STRIX_DFLASH_HD float value(const exec::DraftGraphInput& input, unsigned width,
                                                      std::size_t i) {
        return i / width < input.tap_rows
            ? row_ops::decode_bf16(input.taps[std::size_t{input.tap_begin} * width + i]) : 0.0F;
    }

    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        if (i == 0U && input->clear_failure) *failure = 0U;
        output[i] = value(*input, width, i);
    }
};

struct WidenRoundTaps {
    const RoundDraftNext* next;
    float* output;
    unsigned rows, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * width;
        const auto lane = i / stride;
        output[i] = WidenGraphTaps::value(next[lane].context, width, i % stride);
    }
};

struct GroupedDeltaConvolutionBlocks {
    GroupedDeltaConvolution<std::uint16_t, true> block;
    unsigned rows, delta_width;

    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto offset = i / stride;
        auto body = block;
        body.input += offset * stride;
        body.delta += offset * rows * delta_width;
        body.output += offset * stride;
        body(i % stride);
    }
};

// Context padding never writes the ring, even across a wrap. A null count
// means every row of the query block is live.
struct StoreIndirectKv {
    const float* keys;
    const float* values;
    std::uint16_t* key_cache;
    std::uint16_t* value_cache;
    const std::uint32_t* first;
    const unsigned* live_rows;
    unsigned width;
    unsigned slots;
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        if (live_rows && row >= *live_rows) return;
        namespace cache = attn::cache_rows;
        const auto dst = cache::row_offset({width, slots}, std::uint64_t{*first} + row) + i % width;
        const auto k = cache::encode(keys[i]);
        const auto v = cache::encode(values[i]);
        key_cache[dst] = k;
        value_cache[dst] = v;
        if (failure && (!cache::finite(keys[i]) || !cache::finite(values[i]) ||
                        !cache::finite(k) || !cache::finite(v))) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            atomicOr(failure, 1U);
#else
            *failure |= 1U;
#endif
        }
    }
};

template <class Row, class Input>
struct AtResidentAnchor {
    Row row;
    const Input* input;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        auto body = row;
        body.anchor = input->anchor;
        body(i);
    }
};

// Canonical order of the top-k: larger value first, then the lower id (-0 == +0; NaN never enters).
STRIX_DFLASH_HD inline bool better(float a, std::uint32_t ia, float b, std::uint32_t ib) {
    return a > b || (a == b && ia < ib);
}

// A descending radix key for the same finite-value order. Signed zeros
// are canonical, and lower IDs sort first inside an equal value bucket.
// Zero is reserved for padding and non-finite candidates.
STRIX_DFLASH_HD inline std::uint64_t rank_key(float value, std::uint32_t id) {
    std::uint32_t bits = weight::scalar_float::f2u(value);
    const auto magnitude = bits & 0x7fffffffU;
    if (magnitude >= 0x7f800000U) return 0U;
    if (magnitude == 0U) bits = 0U;
    const auto ordered = (bits & 0x80000000U) != 0U ? ~bits : bits ^ 0x80000000U;
    return (std::uint64_t{ordered} << 32U) | std::uint64_t{static_cast<std::uint32_t>(~id)};
}

STRIX_DFLASH_HD inline std::uint32_t rank_id(std::uint64_t key) {
    return ~static_cast<std::uint32_t>(key);
}

STRIX_DFLASH_HD inline float rank_value(std::uint64_t key, const float* logits) {
    if (key == 0U) return negative_infinity();
    const auto ordered = static_cast<std::uint32_t>(key >> 32U);
    if (ordered == 0x80000000U) return logits[rank_id(key)];  // signed zero is a rank tie, but payload bits stay intact
    return weight::scalar_float::u2f((ordered & 0x80000000U) != 0U ? ordered ^ 0x80000000U : ~ordered);
}

template <unsigned K>
struct TopList {
    float value[K];
    std::uint32_t id[K];
    STRIX_DFLASH_HD void clear() {
        for (unsigned i = 0; i < K; ++i) {
            value[i] = negative_infinity();
            id[i] = 0xffffffffU;
        }
    }
    STRIX_DFLASH_HD void offer(float v, std::uint32_t token, unsigned k) {
        if (!better(v, token, value[k - 1U], id[k - 1U])) return;
        unsigned at = k - 1U;
        while (at > 0U && better(v, token, value[at - 1U], id[at - 1U])) {
            value[at] = value[at - 1U];
            id[at] = id[at - 1U];
            --at;
        }
        value[at] = v;
        id[at] = token;
    }
};

// Stage 1: thread (row, c) keeps the top-k of logits[row][c + i * kTopChunks] (coalesced across c).
struct TopChunks {
    const float* logits;   // [rows][vocab]
    unsigned vocab, k;
    float* values;         // [rows][kTopChunks][k]
    std::uint32_t* ids;
    unsigned* failure;     // raised on a non-finite logit
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / kTopChunks), chunk = static_cast<unsigned>(i % kTopChunks);
        TopList<kMaxTopK> list;
        list.clear();
        const float* in = logits + std::size_t{row} * vocab;
        bool bad = false;
        for (std::size_t j = chunk; j < vocab; j += kTopChunks) {
            const float v = in[j];
            if (!finite(v)) { bad = true; continue; }
            list.offer(v, static_cast<std::uint32_t>(j), k);
        }
        if (bad) reject(failure);
        const auto base = (std::size_t{row} * kTopChunks + chunk) * k;
        for (unsigned j = 0; j < k; ++j) {
            values[base + j] = list.value[j];
            ids[base + j] = list.id[j];
        }
    }
};

// Merge stage: thread (row, m) merges `fan` consecutive lists of k (row has `lists` lists) into one list of k.
struct MergeTop {
    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned lists, fan, k;
    float* out_values;
    std::uint32_t* out_ids;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto outs = lists / fan;
        const auto row = static_cast<unsigned>(i / outs), m = static_cast<unsigned>(i % outs);
        TopList<kMaxTopK> list;
        list.clear();
        const auto first = (std::size_t{row} * lists + std::size_t{m} * fan) * k;
        for (unsigned j = 0; j < fan * k; ++j) list.offer(in_values[first + j], in_ids[first + j], k);
        const auto base = (std::size_t{row} * outs + m) * k;
        for (unsigned j = 0; j < k; ++j) {
            out_values[base + j] = list.value[j];
            out_ids[base + j] = list.id[j];
        }
    }
};

// The two final levels may keep their four intermediate lists in block-local storage.
struct TopMergeTail {
    static constexpr unsigned fan = 16U;
    static constexpr unsigned inputs = kTopChunks / fan;
    static constexpr unsigned local_lists = inputs / fan;

    [[nodiscard]] static constexpr bool admits(unsigned live_lanes, unsigned rows) noexcept {
        return live_lanes == 1U && rows != 0U && rows <= exec::kResidentDraftVerifyRows;
    }

    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned k;
    float* out_values;
    std::uint32_t* out_ids;

    STRIX_DFLASH_HD void intermediate(std::size_t row, unsigned part, float* values, std::uint32_t* ids) const {
        const auto offset = row * inputs * k;
        MergeTop{in_values + offset, in_ids + offset, inputs, fan, k, values, ids}(part);
    }

    STRIX_DFLASH_HD void finish(std::size_t row, const float* values, const std::uint32_t* ids) const {
        const auto offset = row * k;
        MergeTop{values, ids, local_lists, local_lists, k, out_values + offset, out_ids + offset}(0U);
    }
};

// A top-k list of exactly K entries in canonical order; insertion is fully unrolled so a device thread keeps it in
// registers. Holds the same multiset TopList<kMaxTopK> holds with k == K (padding (-inf, ~0) included).
template <unsigned K>
struct RegTopList {
    static_assert(K >= 1U && K <= kMaxTopK);
    float value[K];
    std::uint32_t id[K];
    STRIX_DFLASH_HD void clear() {
        for (unsigned i = 0; i < K; ++i) {
            value[i] = negative_infinity();
            id[i] = 0xffffffffU;
        }
    }
    STRIX_DFLASH_HD void offer(float v, std::uint32_t token) {
        if (!better(v, token, value[K - 1U], id[K - 1U])) return;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned i = 0; i < K; ++i) {
            const bool take = better(v, token, value[i], id[i]);
            const float kept_v = take ? value[i] : v;
            const std::uint32_t kept_id = take ? id[i] : token;
            value[i] = take ? v : value[i];
            id[i] = take ? token : id[i];
            v = kept_v;
            token = kept_id;
        }
    }
};

// One-pass top-k (HIP drafter): one workgroup of `threads` per row. Thread t scans logits[row][t + i * threads]
// (coalesced) into a RegTopList<K>, then the workgroup halves the lists through LDS (absorb) until thread 0 holds the
// row's list. `better` is a strict total order over (value, id) with distinct ids, so the k best of a row are unique
// and every merge tree yields them in the same order: the output equals TopChunks + MergeTop bit for bit (ids, value
// bits, tie order, padding) and the failure word is raised on the same non-finite logits.
struct TopOnePass {
    static constexpr unsigned threads = 256U;
    const float* logits;   // [rows][vocab]
    unsigned vocab;
    float* out_values;     // [rows][K]
    std::uint32_t* out_ids;
    unsigned* failure;

    template <unsigned K>
    STRIX_DFLASH_HD void scan(unsigned row, unsigned t, RegTopList<K>& list) const {
        list.clear();
        const float* in = logits + std::size_t{row} * vocab;
        bool bad = false;
        for (std::size_t j = t; j < vocab; j += threads) {
            const float v = in[j];
            if (!finite(v)) { bad = true; continue; }
            list.offer(v, static_cast<std::uint32_t>(j));
        }
        if (bad) reject(failure);
    }

    // Merge a canonical list of K stored at (values, ids) into `list`; stops at the first entry that cannot enter.
    template <unsigned K>
    STRIX_DFLASH_HD static void absorb(RegTopList<K>& list, const float* values, const std::uint32_t* ids) {
        for (unsigned j = 0; j < K; ++j) {
            if (!better(values[j], ids[j], list.value[K - 1U], list.id[K - 1U])) return;
            list.offer(values[j], ids[j]);
        }
    }

    template <unsigned K>
    STRIX_DFLASH_HD static void store(const RegTopList<K>& list, float* values, std::uint32_t* ids) {
        for (unsigned j = 0; j < K; ++j) {
            values[j] = list.value[j];
            ids[j] = list.id[j];
        }
    }
};

#if defined(__HIPCC__)
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void top_merge_tail_kernel(TopMergeTail tail) {
    static_assert(Threads >= TopMergeTail::local_lists);
    // Each lane owns its list until the final reader crosses the block barrier.
    __shared__ float values[TopMergeTail::local_lists * kMaxTopK];
    __shared__ std::uint32_t ids[TopMergeTail::local_lists * kMaxTopK];
    if (threadIdx.x < TopMergeTail::local_lists)
        tail.intermediate(blockIdx.x, threadIdx.x, values, ids);
    __syncthreads();
    if (threadIdx.x == 0U) tail.finish(blockIdx.x, values, ids);
}
#endif

// Every merge level of one row in one block: the same MergeTop calls, in the
// same order, as the three staged merges, so ids and value bits are identical.
struct TopMergeRows {
    static constexpr unsigned fan = TopMergeTail::fan;
    static constexpr unsigned lists = kTopChunks;
    static constexpr unsigned threads = TopMergeTail::inputs;

    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned k;
    float* out_values;
    std::uint32_t* out_ids;

    // Level 1: list `part` of 1024 / 16 into block-local storage.
    STRIX_DFLASH_HD void first(std::size_t row, unsigned part, float* values, std::uint32_t* ids) const {
        const auto offset = row * lists * k;
        MergeTop{in_values + offset, in_ids + offset, lists, fan, k, values, ids}(part);
    }

    // Levels 2 and 3 read the block-local lists of the previous level.
    STRIX_DFLASH_HD void second(unsigned part, const float* values, const std::uint32_t* ids, float* out,
                                std::uint32_t* out_id) const {
        MergeTop{values, ids, threads, fan, k, out, out_id}(part);
    }

    STRIX_DFLASH_HD void finish(std::size_t row, const float* values, const std::uint32_t* ids) const {
        const auto offset = row * k;
        MergeTop{values, ids, TopMergeTail::local_lists, TopMergeTail::local_lists, k, out_values + offset,
                 out_ids + offset}(0U);
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
__global__ __launch_bounds__(TopMergeRows::threads) void top_merge_rows_kernel(TopMergeRows merge) {
    __shared__ float level1[TopMergeRows::threads * kMaxTopK];
    __shared__ std::uint32_t level1_ids[TopMergeRows::threads * kMaxTopK];
    __shared__ float level2[TopMergeTail::local_lists * kMaxTopK];
    __shared__ std::uint32_t level2_ids[TopMergeTail::local_lists * kMaxTopK];
    merge.first(blockIdx.x, threadIdx.x, level1, level1_ids);
    __syncthreads();
    if (threadIdx.x < TopMergeTail::local_lists) merge.second(threadIdx.x, level1, level1_ids, level2, level2_ids);
    __syncthreads();
    if (threadIdx.x == 0U) merge.finish(blockIdx.x, level2, level2_ids);
}
#endif

#if defined(__HIPCC__)
// HIP body of STRIX_DFLASH_TOPK_ONEPASS: one launch, one TopOnePass::threads workgroup per proposal row (scan +
// LDS halving merge), replacing TopChunks + TopMergeRows. CUDA runs TopChunks + top_merge_rows_kernel.
template <unsigned K>
__global__ __launch_bounds__(TopOnePass::threads) void top_k_onepass_kernel(TopOnePass pass) {
    constexpr unsigned T = TopOnePass::threads;
    __shared__ float values[T * K];
    __shared__ std::uint32_t ids[T * K];
    const unsigned t = threadIdx.x, row = blockIdx.x;
    RegTopList<K> list;
    pass.scan(row, t, list);
    // Writers [s, 2s) publish, readers [0, s) absorb; a level's writes never touch slots read at an earlier level.
    for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
        if (t >= s && t < 2U * s) TopOnePass::store(list, values + t * K, ids + t * K);
        __syncthreads();
        if (t < s) TopOnePass::absorb(list, values + (t + s) * K, ids + (t + s) * K);
    }
    if (t == 0U) TopOnePass::store(list, pass.out_values + std::size_t{row} * K, pass.out_ids + std::size_t{row} * K);
}

namespace detail {
template <unsigned K>
inline bool launch_top_k_onepass_if(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (k != K) return false;
    top_k_onepass_kernel<K><<<rows, TopOnePass::threads, 0, stream>>>(pass);
    return true;
}

template <unsigned... I>
inline hipError_t launch_top_k_onepass(std::integer_sequence<unsigned, I...>, unsigned k, unsigned rows,
                                       const TopOnePass& pass, hipStream_t stream) {
    const bool launched = (launch_top_k_onepass_if<I + 1U>(k, rows, pass, stream) || ...);
    return launched ? hipGetLastError() : hipErrorInvalidValue;
}
}  // namespace detail

// k in [1, kMaxTopK]; rows proposal rows. Output layout [rows][k] (the 3-stage path's unary_/cand_ layout).
inline hipError_t launch_top_k_onepass(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    return detail::launch_top_k_onepass(std::make_integer_sequence<unsigned, kMaxTopK>{}, k, rows, pass, stream);
}
#endif

// Embedding rows of the block: row 0 the anchor, the others the fill token (BF16 table rows widened).
struct EmbedBlock {
    const std::uint16_t* table;  // [vocab][width] BF16
    std::uint32_t anchor, fill;
    unsigned width;
    float* output;               // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto r = static_cast<unsigned>(i / width), c = static_cast<unsigned>(i % width);
        output[i] = decode_bf16(table[std::size_t{r == 0U ? anchor : fill} * width + c]);
    }
};

// Parameters are in physical pass order. The RNG key belongs to the
// request, so moving a request between slots or passes preserves its draws.
struct LaneInput {
    std::uint32_t anchor, position, count;
    double temperature = 0.0;
    std::uint64_t rng_key = 0U;
    bool argmax = false;
    unsigned slot = 0U;
    // Block rows this lane may store in its ring (StoreIndirectKv live_rows).
    // A padded lane of a fixed-width pass borrows a live lane's slot, so it
    // stores nothing; every other lane stores its whole block.
    unsigned store_rows = ~0U;
};

// One physical lane of a resident round. Lanes at or past the live count
// are padding of a fixed-width pass: no proposals and no ring writes.
[[nodiscard]] STRIX_DFLASH_HD constexpr LaneInput round_lane_input(
    const RoundDraftNext& lane, bool padded, bool live) noexcept {
    const auto count = (padded && !lane.frontier.ready) || !live ? 0U : lane.frontier.depth;
    return {lane.context.anchor, lane.context.frontier, count, 0.0, 0U, false, lane.slot, live ? ~0U : 0U};
}

struct TapSlice {
    const std::uint16_t* taps;
    std::uint16_t* keys;
    std::uint16_t* values;
    unsigned offset, position;
};

// A by-value launch argument; the capacity is the block lane band, so one C64 context batch (one slice per lane, plus
// the slice a chunk boundary splits) widens, rotates and stores in one launch each instead of four.
struct TapBlock {
    static constexpr unsigned capacity = attn::lanes::kMaxPreparedBf16BlockLanes;
    TapSlice slices[capacity];
    unsigned count, rows;

    [[nodiscard]] STRIX_DFLASH_HD const TapSlice& at(unsigned packed_row) const {
        unsigned first = 0U, last = count;
        while (last - first > 1U) {
            const unsigned mid = first + (last - first) / 2U;
            if (slices[mid].offset <= packed_row) first = mid;
            else last = mid;
        }
        return slices[first];
    }
};

struct WidenTapBlock {
    TapBlock block;
    unsigned width;
    float* output;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width) + block.slices[0].offset;
        const auto& slice = block.at(row);
        const auto col = i % width;
        output[std::size_t{row} * width + col] = decode_bf16(slice.taps[std::size_t{row - slice.offset} * width + col]);
    }
};

struct EmbedBlocks {
    EmbedBlock block;
    const LaneInput* lanes;
    unsigned rows;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto lane = i / stride;
        auto body = block;
        body.anchor = lanes[lane].anchor;
        body.output += lane * stride;
        body(i % stride);
    }
};

// Skip each block's anchor and keep the proposal rows contiguous for the LM head.
struct PackHeadRows {
    const float* blocks;
    float* output;
    unsigned block, depth, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        const auto source = row / depth * block + row % depth + 1U;
        output[i] = blocks[source * width + i % width];
    }
};

// Ragged head rows of a cohort pass: lane l proposes depth(l) rows (its live picks), packed contiguously in lane
// order, so the head and the top-k run over total() rows instead of lanes * depth. A by-value launch argument.
struct RaggedHeadLayout {
    static constexpr unsigned capacity = 64U;  // lanes of one pass
    std::uint16_t first[capacity + 1U];        // lane l's packed rows are [first[l], first[l + 1])
    unsigned lanes;

    [[nodiscard]] STRIX_DFLASH_HD unsigned total() const { return first[lanes]; }
    [[nodiscard]] STRIX_DFLASH_HD unsigned depth(unsigned lane) const {
        return static_cast<unsigned>(first[lane + 1U]) - static_cast<unsigned>(first[lane]);
    }
    // The lane that owns packed row `row` (row < total()).
    [[nodiscard]] STRIX_DFLASH_HD unsigned lane_of(unsigned row) const {
        unsigned lo = 0U, hi = lanes;
        while (hi - lo > 1U) {
            const unsigned mid = lo + (hi - lo) / 2U;
            if (first[mid] <= row) lo = mid;
            else hi = mid;
        }
        return lo;
    }
};

// depths[l] <= max_depth rows per lane. False when the lanes or the rows do not fit the layout.
template <class Depths>
[[nodiscard]] inline bool make_ragged_head_layout(const Depths& depths, unsigned max_depth, RaggedHeadLayout& out) {
    out = {};
    unsigned total = 0U, lane = 0U;
    for (const auto depth : depths) {
        if (lane == RaggedHeadLayout::capacity || depth > max_depth) return false;
        out.first[lane++] = static_cast<std::uint16_t>(total);
        total += static_cast<unsigned>(depth);
        if (total > 0xffffU) return false;
    }
    out.first[lane] = static_cast<std::uint16_t>(total);
    out.lanes = lane;
    return lane != 0U;
}

// PackHeadRows with a depth per lane: packed row r of lane l reads block row r + 1 of that lane's block.
struct PackRaggedHeadRows {
    const float* blocks;
    float* output;
    RaggedHeadLayout layout;
    unsigned block, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width);
        const auto lane = layout.lane_of(row);
        const auto source = std::size_t{lane} * block + (row - layout.first[lane]) + 1U;
        output[i] = blocks[source * width + i % width];
    }
};

// Per-row records of the packed rows back into the uniform [lane][depth] layout the selector and the paths read.
// Rows past a lane's depth take `fill` (finite scores and a valid id: they are never read as picks).
template <class T>
struct ScatterRaggedRows {
    const T* packed;   // [layout.total()][width]
    T* uniform;        // [lanes][depth][width]
    RaggedHeadLayout layout;
    unsigned depth, width;
    T fill;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width);
        const auto lane = row / depth, step = row % depth;
        uniform[i] = step < layout.depth(lane)
            ? packed[(std::size_t{layout.first[lane]} + step) * width + i % width] : fill;
    }
};

// After the paths of a ragged pass: rows past a lane's depth (its LaneRequest::count) hold pick 0 and confidence 0,
// as BatchPaths writes them for a lane of count 0. The scattered fill rows would otherwise carry the selector's
// probability of a fill candidate (1 / K, or 1 with one candidate). Element i is row i of [lanes][depth].
struct ClearDeadRows {
    std::uint32_t* picks;
    float* confidence;
    RaggedHeadLayout layout;
    unsigned depth;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i);
        if (row % depth < layout.depth(row / depth)) return;
        picks[i] = 0U;
        confidence[i] = 0.0F;
    }
};

struct AddRound {
    float* x;
    const float* branch;
    STRIX_DFLASH_HD void operator()(std::size_t i) const { x[i] = bf16_round(x[i] + branch[i]); }
};

// Selector edge scores s[j][p][c] = cap(unary[j][c] + sum_q pred[prev][q] h[j][q] succ[cand[j][c]][q]),
// prev = the anchor at step 0 (p = 0 only), else cand[j - 1][p].
struct EdgeScores {
    const float* unary;               // [k][K]
    const std::uint32_t* cand;        // [k][K]
    const float* hidden;              // [k][rank]
    const std::uint16_t* pred;        // [vocab][rank] BF16
    const std::uint16_t* succ;        // [vocab][rank] BF16
    std::uint32_t anchor, vocab;
    unsigned K, rank;
    float softcap;
    bool cap_before;
    float* scores;                    // [k][K][K]
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto c = static_cast<unsigned>(i % K), p = static_cast<unsigned>((i / K) % K), j = static_cast<unsigned>(i / (K * K));
        if (j == 0U && p != 0U) {
            scores[i] = negative_infinity();
            return;
        }
        const std::uint32_t prev = j == 0U ? (anchor < vocab ? anchor : vocab - 1U) : cand[std::size_t{j - 1U} * K + p];
        const std::uint32_t next = cand[std::size_t{j} * K + c];
        // A non-finite head row may leave holes in its top-k. Never use the
        // sentinel id (or an invalid predecessor) to address the codebooks.
        if (prev >= vocab || next >= vocab) {
            reject(failure);
            scores[i] = negative_infinity();
            return;
        }
        const std::uint16_t* a = pred + std::size_t{prev} * rank;
        const std::uint16_t* b = succ + std::size_t{next} * rank;
        const float* h = hidden + std::size_t{j} * rank;
        const float dot = ordered_dot(rank, [&](unsigned q) {
            return (decode_bf16(a[q]) * h[q]) * decode_bf16(b[q]);
        });
        float u = unary[std::size_t{j} * K + c];
        if (softcap > 0.0F && cap_before) u = softcap * std::tanh(u / softcap);
        float e = u + dot;
        if (!finite(e)) reject(failure);
        if (softcap > 0.0F && !cap_before) e = softcap * std::tanh(e / softcap);
        scores[i] = e;
    }
};

struct BatchEdgeScores {
    EdgeScores edge;
    const LaneInput* lanes;
    unsigned depth;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{depth} * edge.K * edge.K;
        const auto lane = i / stride;
        const auto first_row = lane * depth;
        auto body = edge;
        body.unary += first_row * body.K;
        body.cand += first_row * body.K;
        body.hidden += first_row * body.rank;
        body.scores += lane * stride;
        body.anchor = lanes[lane].anchor;
        body(i % stride);
    }
};

[[nodiscard]] inline const float* path_score_storage(unsigned selector_rank, bool tail_overlap,
                                                     const float* unary, const float* edges) noexcept {
    return selector_rank == 0U && tail_overlap ? unary : edges;
}

// Greedy path over the edge scores (one thread): the argmax per step from the chosen predecessor (ties: lower index).
// Without a selector (K = 1 candidates per row) it is the per-row argmax.
struct GreedyPath {
    const float* scores;           // [k][K][K]
    const std::uint32_t* cand;     // [k][K]
    unsigned steps, K;
    std::uint32_t* picks;          // [k] token ids
    float* confidence = nullptr;   // optional [k]: softmax of the chosen option over its K edge scores
    STRIX_DFLASH_HD void operator()(std::size_t) const {
        unsigned prev = 0U;
        for (unsigned j = 0; j < steps; ++j) {
            const float* row = scores + (std::size_t{j} * K + (j == 0U ? 0U : prev)) * K;
            unsigned best = 0U;
            for (unsigned c = 1; c < K; ++c)
                if (row[c] > row[best]) best = c;
            prev = best;
            picks[j] = cand[std::size_t{j} * K + best];
            if (confidence) confidence[j] = ::strix::spec::pick_confidence::candidate_confidence(row, K, best);
        }
    }
};

// One thread walks one independent selector path. Coupled target verification
// only needs the selected IDs and their confidence for row budgeting.
template <bool Sampled>
struct BatchPaths {
    const float* scores;
    const std::uint32_t* candidates;
    const LaneInput* lanes;
    unsigned depth, K, vocabulary;
    std::uint32_t* picks;
    float* confidence;
    unsigned* failure;

    STRIX_DFLASH_HD void operator()(std::size_t lane) const {
        const auto first = lane * depth;
        const auto* edges = scores + first * K * K;
        const auto* ids = candidates + first * K;
        auto* selected = picks + first;
        auto* claims = confidence + first;
        const auto input = lanes[lane];
        if (input.count == 0U) {
            for (unsigned row = 0U; row < depth; ++row) {
                selected[row] = 0U;
                claims[row] = 0.0F;
            }
            return;
        }
        bool greedy = !Sampled;  // a non-const flag: the constant template test is no MSVC C4127 under /WX
        greedy = greedy || input.temperature == 0.0 || K == 1U;
        if (greedy) {
            GreedyPath{edges, ids, depth, K, selected, claims}(0U);
            return;
        }
        unsigned previous = 0U;
        std::uint32_t tokens[kMaxTopK];
        double probabilities[kMaxTopK];
        for (unsigned row = 0; row < input.count; ++row) {
            const auto offset = std::size_t{row} * K;
            const auto position = std::uint64_t{input.position} + row + 1U;
            const auto draw = speculation_rng_detail::uniform(input.rng_key, position, SpeculationRandomDrawClass::serial_target);
            ResidentTokenDraft draft{};
            previous = sample_compact_draft_row(edges + (offset + previous) * K, ids + offset, K, vocabulary,
                input.temperature, input.argmax, draw, position, tokens, probabilities, draft);
            if (previous == K) {
                reject(failure);
                return;
            }
            selected[row] = draft.token;
            for (unsigned col = 0; col < K; ++col)
                if (tokens[col] == draft.token) claims[row] = static_cast<float>(probabilities[col]);
        }
        for (unsigned row = input.count; row < depth; ++row) {
            selected[row] = 0U;
            claims[row] = 0.0F;
        }
    }
};

// Sample in selector order, then store the complete q in token order for the
// target's residual search. The chosen column conditions the next edge row.
struct SamplePath {
    const float* scores;            // [steps][K][K]
    const std::uint32_t* candidates; // [steps][K]
    unsigned steps, K, vocabulary;
    double temperature;
    bool coupled, argmax;
    const exec::ResidentDraftVerifyInput* input;
    std::uint32_t* picks;           // [steps]
    std::uint32_t* tokens;          // [steps][K]
    double* probabilities;         // [steps][K]
    ResidentTokenDraftBatch* batch;
    unsigned* failure;

    STRIX_DFLASH_HD void operator()(std::size_t) const {
        *batch = {};
        if (*failure != 0U) return;
        if (steps == 0U || steps >= exec::kResidentDraftVerifyRows || steps >= exec::resident_draft_verify_room(*input) ||
            K == 0U || K > kMaxTopK || !(temperature > 0.0 && temperature - temperature == 0.0)) {
            *failure = 1U;
            return;
        }
        unsigned previous = 0U;
        for (unsigned row = 0U; row < steps; ++row) {
            const auto begin = std::size_t{row} * K;
            const float* edge = scores + (begin + previous) * K;
            const auto position = std::uint64_t{input->frontier} + row + 1U;
            const auto draw = speculation_rng_detail::uniform(input->rng_key, position, coupled ?
                SpeculationRandomDrawClass::serial_target : SpeculationRandomDrawClass::draft_proposal);
            previous = sample_compact_draft_row(edge, candidates + begin, K, vocabulary, temperature, argmax, draw,
                position, tokens + begin, probabilities + begin, batch->rows[row]);
            if (previous == K) {
                *failure = 1U;
                return;
            }
            picks[row] = batch->rows[row].token;
        }
        batch->lease = input->lease;
        batch->count = steps;
    }
};

}  // namespace strix::spec::dflash::row_ops
