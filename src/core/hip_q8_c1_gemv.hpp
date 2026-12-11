#pragma once

#include "core/q8_c1_geometry.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/hip_wave32_dpp.hpp"

#include <hip/hip_runtime.h>

namespace strix::core::q8_c1 {

// Every arm keeps the bound projection's bits. Defaults follow the gfx1151
// device receipts: the head pairing is opt-in because the incumbent wave8 head
// already streams at the measured roof; the ordered HC chains and the rank-256
// up copy are opt-in (ordered measured slower, up neutral).
inline bool head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_Q8_C1_HEAD", false);
    return enabled;
}

inline bool shared_down_enabled() {
    static const bool enabled = envcfg::flag("STRIX_Q8_C1_SHARED_DOWN", true);
    return enabled;
}

// Two output rows per CTA on the admitted FP32 split-K HC down/inject path.
inline bool hc_splitk_enabled() {
    static const bool enabled = envcfg::flag("STRIX_Q8_C1_HC", true);
    return enabled;
}

inline bool hc_ordered_enabled() {
    static const bool enabled = envcfg::flag("STRIX_Q8_C1_HC_ORDERED", false);
    return enabled;
}

inline bool hc_up_enabled() {
    static const bool enabled = envcfg::flag("STRIX_Q8_C1_HC_UP", false);
    return enabled;
}

// The Q8_0 block stride is 34 bytes. A native vector starting on its first
// code can be misaligned. Read from a dword boundary and unpack the same bits.
struct CodesAndScale {
    PackedCodes codes;
    std::uint16_t scale;

    __device__ __forceinline__ float multiplier() const {
        return __half2float(__ushort_as_half(scale));
    }
};

template <unsigned Codes>
__device__ __forceinline__ CodesAndScale load_codes(const unsigned char* group, unsigned feature) {
    // A vector typedef cannot lower its natural alignment, so copy from the
    // dword-aligned window: the target emits one dword-aligned vector load.
    using Words = std::uint32_t __attribute__((ext_vector_type(Codes / 2U)));
    static_assert(sizeof(Words) == 2U * Codes);
    const auto window = code_window<Codes>(feature);
    Words words;
    __builtin_memcpy(&words, __builtin_assume_aligned(group + window.offset, 4U), sizeof(words));
    const auto scale = *reinterpret_cast<const std::uint16_t*>(group + feature / block_features * block_bytes);
    return {unpack_codes<Codes>(window, words), scale};
}

template <unsigned Count, class Add>
__device__ __forceinline__ void lane_tree(float (&partial)[Count], unsigned lane, const Add& add) {
#pragma unroll
    for (unsigned distance = 16U; distance != 0U; distance /= 2U) {
#pragma unroll
        for (unsigned leaf = 0; leaf < Count; ++leaf) {
            const float partner = hip_wave32_dpp::down_tree32(partial[leaf], distance);
            if (lane < distance) partial[leaf] = add(partial[leaf], partner);
        }
    }
}

template <class Add>
__device__ __forceinline__ float leaf_tree(float* partial, const Add& add) {
#pragma unroll
    for (unsigned distance = leaves / 2U; distance != 0U; distance /= 2U) {
#pragma unroll
        for (unsigned leaf = 0; leaf < leaves / 2U; ++leaf)
            if (leaf < distance) partial[leaf] = add(partial[leaf], partial[leaf + distance]);
    }
    return partial[0];
}

// One activation load is shared by the independent virtual-256 chains of two
// weight rows. Each leaf still accumulates increasing K, then folds 16..1
// across lanes and 4..1 across its eight leaves in the binding's operand order.
template <unsigned Waves, class Input, class Decode, class Add, class Store>
__device__ __forceinline__ void paired_rows(const Input* input, const void* weights, unsigned width,
                                          unsigned outputs, const Decode& decode, const Add& add,
                                          const Store& store) {
    const unsigned lane = threadIdx.x % lanes;
    const auto first = output_row(blockIdx.x, Waves, threadIdx.x / lanes);
    if (first >= outputs) return;
    const auto row_bytes = static_cast<std::uint64_t>(width / block_features) * block_bytes;
    const auto* row = static_cast<const unsigned char*>(weights) + first * row_bytes;
    const bool paired = first + 1U < outputs;
    float partial[rows_per_wave][leaves]{};
    const unsigned feature = lane * leaves;
    for (unsigned group = 0; group < width / group_features; ++group) {
        const auto* tile = row + static_cast<std::uint64_t>(group) * group_bytes;
        const auto lo = load_codes<leaves>(tile, feature);
        CodesAndScale hi{};
        if (paired) hi = load_codes<leaves>(tile + row_bytes, feature);
        Input activation[leaves];
        const auto* x = input + static_cast<std::uint64_t>(group) * group_features + feature;
        __builtin_memcpy(activation, __builtin_assume_aligned(x, 16U), sizeof(activation));
        const float lo_scale = lo.multiplier();
        const float hi_scale = hi.multiplier();
#pragma unroll
        for (unsigned leaf = 0; leaf < leaves; ++leaf) {
            const float a = decode(activation + leaf);
            partial[0][leaf] += a * (lo_scale * static_cast<float>(lo.codes.code(leaf)));
            if (paired) partial[1][leaf] += a * (hi_scale * static_cast<float>(hi.codes.code(leaf)));
        }
    }
    lane_tree(partial[0], lane, add);
    if (paired) lane_tree(partial[1], lane, add);
    if (lane == 0U) {
        store(static_cast<unsigned>(first), leaf_tree(partial[0], add));
        if (paired) store(static_cast<unsigned>(first + 1U), leaf_tree(partial[1], add));
    }
}

// For one output, split K by original leaf ownership. Each wave computes two
// complete stride-256 chains and folds its lanes. LDS carries just those eight
// completed leaves to the unchanged final tree. No cross-chunk partial sums.
template <class Input, class Decode, class Add, class Store>
__device__ __forceinline__ void split_one(const Input* input, const void* weights, unsigned width,
                                        const Decode& decode, const Add& add, const Store& store) {
    __shared__ float reduced[leaves];
    const unsigned wave = threadIdx.x / lanes;
    const unsigned lane = threadIdx.x % lanes;
    const auto* blocks = static_cast<const hip_ggml::Q8Block*>(weights);
    float partial[split_leaves]{};
    for (std::uint64_t base = lane * leaves + split_leaf(wave, 0U); base < width; base += group_features) {
        const auto& block = blocks[base / block_features];
        const float scale = __half2float(block.scale);
#pragma unroll
        for (unsigned local = 0; local < split_leaves; ++local)
            partial[local] += decode(input + base + local) *
                (scale * static_cast<float>(block.values[base % block_features + local]));
    }
    lane_tree(partial, lane, add);
    if (lane == 0U) {
#pragma unroll
        for (unsigned local = 0; local < split_leaves; ++local) reduced[split_leaf(wave, local)] = partial[local];
    }
    __syncthreads();
    if (threadIdx.x == 0U) store(0U, leaf_tree(reduced, add));
}

} // namespace strix::core::q8_c1
