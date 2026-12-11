#pragma once

// HIP body of the residual transition (residual_mix::TransitionArgs, contract and admission in core/residual_mix.hpp;
// the CUDA body is cuda/core/mix_cuda_transition.cuh). Its own header so that only a binder instantiates the kernel:
// the readout's mix_rows body, the RMS bf16 traits and the add expression come from the shared homes.
#if !defined(__HIPCC__)
#error "core/residual_transition_hip.hpp is the HIP body; include core/residual_mix.hpp for the contract"
#endif

#include "core/residual_mix.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "ops/norm/row_reduction.hpp"
#include "strix/exec/route_counters.hpp"

#include <optional>

namespace strix::core::residual_mix {
namespace detail {

// HIP body of TransitionArgs (admission: hip_transition_admits). One block in the paired-bank geometry of launch_mix
// for one row (kPairedBankThreads x bank_count threads, bank_count >= 2):
//   prologue  the AddArgs expression (__fadd_rn, then bf16_round when round_bf16) for every element, all operands read
//             (block barrier) before any store to the current bank, then a block barrier (the readout reads it back through the workgroup fence);
//   readout   mix_rows (one row), the incumbent paired-bank body (register form for width <= kMixRegisterWidth);
//   epilogue  per normed query, the register form of rmsnorm_strided_kernel<Bf16ScaleSqrtDivTraits, 256> (the
//             enqueue_rms_bf16_rows parallel leaf) at virtual lane y * kPairedBankThreads + x: the same lane chains,
//             weights, 256-lane LDS halving tree, factor and output expression.
inline constexpr unsigned kTransitionNormLanes = 256;
inline constexpr unsigned kTransitionNormRegs = kTransitionMaxWidth / kTransitionNormLanes;
inline constexpr unsigned kTransitionAddRegs = kTransitionMaxWidth / (2U * kPairedBankThreads);

template <bool Normalized>
static __global__ void __launch_bounds__(kPairedBankThreads * kMaxBanks) transition(TransitionArgs args) {
    using Traits = ops::norm::Bf16ScaleSqrtDivTraits;
    __shared__ float scratch[kPairedBankThreads * kMaxBanks];
    __shared__ float inverse[kMaxBanks];
    __shared__ float probability[kMaxQueries][kMaxBanks];
    static_assert(kTransitionNormLanes <= kPairedBankThreads * kMaxBanks);
    const unsigned threads = blockDim.x * blockDim.y;
    const unsigned lane = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned width = args.mix.width;
    // Row blockIdx.x of the launch (rows > 1: prefill chunks; admission keeps the prologue to one row). Every row runs
    // the one-row body on its own [width] slices, so its bits do not depend on the row count or its place in the grid.
    const unsigned row = blockIdx.x;
    const std::size_t base = std::size_t{row} * width;
    if (args.add.lhs != nullptr) {
        // The contract lets the add operands alias any image, a shifted window of the current bank included, so every
        // operand is read before any store: the block's sums stay in registers across a barrier, then are stored.
        // threads >= 2 x kPairedBankThreads (admission: bank_count >= 2) covers width <= kTransitionMaxWidth.
        float sums[kTransitionAddRegs];
#pragma unroll
        for (unsigned k = 0; k < kTransitionAddRegs; ++k) {
            const unsigned i = lane + k * threads;
            sums[k] = 0.0F;
            if (i < width) {
                const float sum = __fadd_rn(args.add.lhs[i], args.add.rhs[i]);
                sums[k] = args.add.round_bf16 ? gi::bf16_round(sum) : sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < kTransitionAddRegs; ++k) {
            const unsigned i = lane + k * threads;
            if (i < width) args.add.output[i] = sums[k];
        }
        __syncthreads();
    }
    mix_rows<Normalized, true>(args.mix, row, gridDim.x, scratch, inverse, probability);
    const bool norm_lane = lane < kTransitionNormLanes;
    for (unsigned q = 0; q < args.mix.query_count; ++q) {
        const TransitionNorm& norm = args.norm[q];
        if (norm.output == nullptr) continue;  // the same for every thread of the block
        const float* raw = args.mix.output[q] + base;
        float v[kTransitionNormRegs], weight[kTransitionNormRegs];
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            v[k] = norm_lane && i < width ? raw[i] : 0.0F;
        }
        float squares = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (norm_lane && i < width)
                squares = ops::norm::square_step<ops::norm::square_form_of<Traits>()>(squares, v[k]);
        }
        // Branch-free gain loads (index clamped into the row, then a select; without a gain the raw row's bytes are
        // read and dropped): a load under a condition waits for its own round trip before the next is issued.
        const bool has_gain = norm.gain != nullptr;
        const auto* const gain = has_gain ? norm.gain : reinterpret_cast<const std::uint16_t*>(raw);
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            const float x = Traits::load(gain, 0, i < width ? i : width - 1U);
            weight[k] = has_gain && norm_lane && i < width ? x : 1.0F;
        }
        const float sum = ops::norm::lds_halving_sum_lanes<kTransitionNormLanes>(scratch, squares, lane);
        const float factor = Traits::inv_sqrt(sum / static_cast<float>(width) + args.norm_epsilon);
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (norm_lane && i < width)
                ops::norm::rmsnorm_emit<Traits>(norm.gain, 0, norm.output + base, 0, ops::norm::NoStore{}, i, v[k],
                                                factor, weight[k]);
        }
    }
}

// The epilogue of transition<> for one normed query, run by ONE block of kPairedBankThreads threads (the producer
// block of a ReadoutTail): thread x holds virtual lanes x and x + kPairedBankThreads of the 256-lane form, each with
// the transition's lane chain (square_step over i = lane + k * 256). The first level of the 256-lane LDS halving tree
// (s[l] + s[l + 128]) is the in-register sum of the two virtual lanes; the remaining levels are
// lds_halving_sum_lanes<kPairedBankThreads>, the same pairs in the same order. Factor and output expression are the
// transition's, so every stored bit equals launch_transition's normalized image of the same raw row.
__device__ __forceinline__ void transition_norm_one_block(const float* raw, const TransitionNorm& norm, unsigned width,
                                                          float epsilon) {
    using Traits = ops::norm::Bf16ScaleSqrtDivTraits;
    constexpr unsigned kHalves = kTransitionNormLanes / kPairedBankThreads;
    static_assert(kHalves == 2U, "the first tree level is one in-register add");
    __shared__ float scratch[kPairedBankThreads];
    __syncthreads();  // the readout's stores of `raw` (this block) are complete
    float v[kHalves][kTransitionNormRegs];
    float squares[kHalves];
#pragma unroll
    for (unsigned h = 0; h < kHalves; ++h) {
        const unsigned lane = threadIdx.x + h * kPairedBankThreads;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            v[h][k] = i < width ? raw[i] : 0.0F;
        }
        squares[h] = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (i < width) squares[h] = ops::norm::square_step<ops::norm::square_form_of<Traits>()>(squares[h], v[h][k]);
        }
    }
    const float sum = ops::norm::lds_halving_sum_lanes<kPairedBankThreads>(scratch, squares[0] + squares[1],
                                                                            threadIdx.x);
    const float factor = Traits::inv_sqrt(sum / static_cast<float>(width) + epsilon);
#pragma unroll
    for (unsigned h = 0; h < kHalves; ++h) {
        const unsigned lane = threadIdx.x + h * kPairedBankThreads;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (i < width) {
                const float weight = norm.gain ? Traits::load(norm.gain, 0, i) : 1.0F;
                ops::norm::rmsnorm_emit<Traits>(norm.gain, 0, norm.output, 0, ops::norm::NoStore{}, i, v[h][k], factor,
                                                weight);
            }
        }
    }
}

}  // namespace detail

// ReadoutTail's `After` for a readout whose consumer is the layer-input RMS (the pass-0 read+norm site): the last block
// stores the normalized image of the readout row that launch_transition(norm = {gain, output}) would store.
// Admission: tail_readout_norm_admits.
struct TransitionNormAfter {
    TransitionNorm norm{};
    float epsilon{};
    __device__ void operator()(const MixArgs& mix) const {
        if (norm.output != nullptr) detail::transition_norm_one_block(mix.output[0], norm, mix.width, epsilon);
    }
};

// The readout shapes whose transition epilogue TransitionNormAfter reproduces: a ReadoutTail readout (tail_readout_admits)
// of one query, the width range try_launch_residual_read_norm binds, a BF16 gain and no quantized image.
[[nodiscard]] inline bool tail_readout_norm_admits(const MixArgs& mix, const TransitionNorm& norm) {
    return tail_readout_admits(mix) && mix.query_count == 1U && mix.width > detail::kTransitionNormLanes &&
           mix.width <= kTransitionMaxWidth && norm.output != nullptr && !norm.codes && !norm.deltas && !norm.sums;
}

// One launch for the add -> bank readout -> layer-input RMS chain of args.mix.rows token rows (one block per row; the
// add prologue for one row only): every image the launch_add, launch_mix and enqueue_rms_bf16_rows (parallel) leaves
// store, with their bits (HIP transition fixture).
inline Error launch_transition(const TransitionArgs& args, Stream stream) {
    if (!hip_transition_admits(args) || args.mix.rows > detail::kGridLimit) return invalid_value;
    const dim3 threads(detail::kPairedBankThreads, args.mix.bank_count);
    if (args.mix.normalized) detail::transition<true><<<args.mix.rows, threads, 0, stream>>>(args);
    else detail::transition<false><<<args.mix.rows, threads, 0, stream>>>(args);
    return detail::last_error();
}

// Split schedule of the one-row transition (and of the one-row readout, a transition with no norm): the row's work on
// kSplitGroups workgroups instead of one, every stored bit equal to launch_transition / launch_mix (paired-bank
// register schedule) of the same arguments. The one-block body reduces each bank's chains c_l (virtual lanes
// l = 0..255, chain over i = l + 256 k, k ascending) with the halving tree s[l] = s[l] + s[l + h], h = 128 .. 1. After the
// levels h = 128 .. kSplitGroups, slot x holds the tree of the lanes l == x (mod kSplitGroups) only, so workgroup g owns
// those lanes (one wave32 per bank, lane j = virtual lane g + kSplitGroups j: its levels are xor-free shuffles
// s_j + s_{j+h}, h = 16 .. 1, the same pairs and operand order) and publishes slot g; after a grid barrier every
// workgroup finishes the levels h = kSplitGroups / 2 .. 1 over the published slots in the same order. Phases: bank
// squares (raw banks only), scores (then the softmax in every workgroup, the same expressions), norm squares (when a
// query has a norm). Workgroup g stores the elements i == g (mod kSplitGroups): those of its lanes.
// Scratch: one counter word (zero before the launch; the last workgroup out returns it to zero, so a captured graph
// replays the node) and kSplitPartials floats. The grid is kSplitGroups tiny blocks: all co-resident on gfx1151.
inline constexpr unsigned kSplitGroups = 8;
inline constexpr unsigned kSplitLanes = detail::kTransitionNormLanes / kSplitGroups;  // one wave32
inline constexpr unsigned kSplitPartials = kSplitGroups * (kMaxBanks + kMaxQueries * kMaxBanks + kMaxQueries);
static_assert(kSplitLanes == 32U && 2U * detail::kPairedBankThreads == detail::kTransitionNormLanes);

struct SplitScratch {
    unsigned* counter{};
    float* partials{};  // kSplitPartials floats
};

namespace detail {

// Arrive at phase `target / kSplitGroups` of the grid barrier and wait for every workgroup (device-scope fences around
// the counter, as the controller site's wait). Bounded: a lost arrival traps instead of hanging.
__device__ __forceinline__ void split_grid_sync(unsigned* counter, unsigned target, unsigned linear) {
    __threadfence();
    __syncthreads();
    if (linear == 0U) {
        atomicAdd(counter, 1U);
        for (unsigned spins = 0U; __hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target;
             ++spins) {
            if (spins == (1U << 26U)) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
}

// The levels h = 16 .. 1 of one wave's 32 slots (lane j + h, j < h, the right operand).
__device__ __forceinline__ float split_wave_tree(float part) {
#pragma unroll
    for (unsigned h = kSplitLanes / 2U; h > 0U; h >>= 1U) part = part + __shfl_down(part, h, kSplitLanes);
    return part;
}

// The levels h = kSplitGroups / 2 .. 1 over the published slots p[0 .. kSplitGroups).
__device__ __forceinline__ float split_finish_tree(const float* p) {
    float s[kSplitGroups];
#pragma unroll
    for (unsigned x = 0; x < kSplitGroups; ++x) s[x] = p[x];
#pragma unroll
    for (unsigned h = kSplitGroups / 2U; h > 0U; h >>= 1U)
#pragma unroll
        for (unsigned x = 0; x < h; ++x) s[x] = s[x] + s[x + h];
    return s[0];
}

// Grid (kSplitGroups), block (kSplitLanes, bank_count): wave y holds bank y's values of the workgroup's lanes.
template <bool Normalized>
static __global__ void __launch_bounds__(kSplitLanes * kMaxBanks) transition_split(TransitionArgs args, SplitScratch split) {
    using Traits = ops::norm::Bf16ScaleSqrtDivTraits;
    __shared__ float stash[kMaxBanks][kMixRegs][kSplitLanes];
    __shared__ float raw_row[kMaxQueries][kMixRegs][kSplitLanes];
    __shared__ float inverse[kMaxBanks];
    __shared__ float probability[kMaxQueries][kMaxBanks];
    __shared__ float factor[kMaxQueries];
    const MixArgs& mix = args.mix;
    const unsigned g = blockIdx.x, j = threadIdx.x, bank = threadIdx.y;
    const unsigned linear = bank * kSplitLanes + j, threads = kSplitLanes * mix.bank_count;
    const unsigned lane = g + kSplitGroups * j;  // the virtual lane of the one-block form
    const unsigned width = mix.width, banks = mix.bank_count, queries = mix.query_count;
    float* const squares_part = split.partials;
    float* const score_part = squares_part + kSplitGroups * kMaxBanks;
    float* const norm_part = score_part + kSplitGroups * kMaxQueries * kMaxBanks;
    unsigned phase = 0U;

    float v[kMixRegs];
    load_strided(mix.banks[bank], width, lane, v);
#pragma unroll
    for (unsigned k = 0; k < kMixRegs; ++k) stash[bank][k][j] = v[k];
    float scale = 1.0F;
    if constexpr (!Normalized) {
        const float part = split_wave_tree(square_chain(v, width, lane));
        if (j == 0U) squares_part[bank * kSplitGroups + g] = part;
        split_grid_sync(split.counter, ++phase * kSplitGroups, linear);
        scale = rms_inverse(split_finish_tree(squares_part + bank * kSplitGroups), width, mix.epsilon);
        if (j == 0U) inverse[bank] = scale;
    }
    for (unsigned q = 0; q < queries; ++q) {
        float learned[kMixRegs];
        load_strided(mix.queries + std::size_t{q} * width, width, lane, learned);
        const float part = split_wave_tree(dot_chain<Normalized>(learned, v, width, lane, scale));
        if (j == 0U) score_part[(q * kMaxBanks + bank) * kSplitGroups + g] = part;
    }
    split_grid_sync(split.counter, ++phase * kSplitGroups, linear);
    const float score_scale = 1.0F / pool::sqrt_rn(static_cast<float>(width));
    if (j == 0U)
        for (unsigned q = 0; q < queries; ++q)
            probability[q][bank] = split_finish_tree(score_part + (q * kMaxBanks + bank) * kSplitGroups) * score_scale;
    __syncthreads();
    if (linear < queries) softmax_banks(probability[linear], banks);
    __syncthreads();
    // The workgroup's elements i = lane(jj) + 256 k: emit_registers' bank-ordered chain.
    for (unsigned slot = linear; slot < kMixRegs * kSplitLanes; slot += threads) {
        const unsigned k = slot / kSplitLanes, jj = slot % kSplitLanes;
        const unsigned i = g + kSplitGroups * jj + k * kTransitionNormLanes;
        if (i >= width) continue;
        for (unsigned q = 0; q < queries; ++q) {
            float value = 0.0F;
            for (unsigned b = 0; b < banks; ++b) {
                const float x = stash[b][k][jj];
                value = fmaf(probability[q][b], Normalized ? x : x * inverse[b], value);
            }
            mix.output[q][i] = value;
            raw_row[q][k][jj] = value;
        }
    }
    bool any_norm = false;
    for (unsigned q = 0; q < queries; ++q) any_norm = any_norm || args.norm[q].output != nullptr;
    if (any_norm) {
        __syncthreads();
        // Norm squares: transition<>'s lane chain of virtual lane `lane` (wave q holds query q; queries <= bank_count is
        // not required: a wave takes queries bank, bank + bank_count, ...).
        for (unsigned q = bank; q < queries; q += banks) {
            if (args.norm[q].output == nullptr) continue;
            float squares = 0.0F;
#pragma unroll
            for (unsigned k = 0; k < kMixRegs; ++k) {
                const unsigned i = lane + k * kTransitionNormLanes;
                if (i < width)
                    squares = ops::norm::square_step<ops::norm::square_form_of<Traits>()>(squares, raw_row[q][k][j]);
            }
            const float part = split_wave_tree(squares);
            if (j == 0U) norm_part[q * kSplitGroups + g] = part;
        }
        split_grid_sync(split.counter, ++phase * kSplitGroups, linear);
        if (linear < queries && args.norm[linear].output != nullptr)
            factor[linear] = Traits::inv_sqrt(split_finish_tree(norm_part + linear * kSplitGroups) /
                                                  static_cast<float>(width) + args.norm_epsilon);
        __syncthreads();
        for (unsigned slot = linear; slot < kMixRegs * kSplitLanes; slot += threads) {
            const unsigned k = slot / kSplitLanes, jj = slot % kSplitLanes;
            const unsigned i = g + kSplitGroups * jj + k * kTransitionNormLanes;
            if (i >= width) continue;
            for (unsigned q = 0; q < queries; ++q) {
                const TransitionNorm& norm = args.norm[q];
                if (norm.output == nullptr) continue;
                const float weight = norm.gain != nullptr ? Traits::load(norm.gain, 0, i) : 1.0F;
                ops::norm::rmsnorm_emit<Traits>(norm.gain, 0, norm.output, 0, ops::norm::NoStore{}, i, raw_row[q][k][jj],
                                                factor[q], weight);
            }
        }
    }
    // Exit: the last workgroup out returns the counter to zero (every workgroup has passed its last wait).
    __syncthreads();
    if (linear == 0U && atomicAdd(split.counter, 1U) == (phase + 1U) * kSplitGroups - 1U) atomicExch(split.counter, 0U);
}

}  // namespace detail

// The arguments the split schedule stores the bits of: one row, no add prologue, more than one bank (the paired-bank
// schedule of launch_mix / launch_transition), the register width, no a8g32 image, and the scratch.
[[nodiscard]] inline bool split_admits(const TransitionArgs& args, const SplitScratch& split) {
    return split.counter != nullptr && split.partials != nullptr && args.mix.rows == 1U && !has_prologue(args) &&
           args.mix.width > 0U && args.mix.width <= detail::kMixRegisterWidth && hip_transition_admits(args);
}

// launch_transition (or launch_mix, when no query has a norm) of one row on kSplitGroups workgroups: the same images,
// the same bits. invalid_value, nothing launched, where split_admits refuses.
inline Error launch_transition_split(const TransitionArgs& args, const SplitScratch& split, Stream stream) {
    if (!split_admits(args, split)) return invalid_value;
    const dim3 threads(kSplitLanes, args.mix.bank_count);
    if (args.mix.normalized) detail::transition_split<true><<<kSplitGroups, threads, 0, stream>>>(args, split);
    else detail::transition_split<false><<<kSplitGroups, threads, 0, stream>>>(args, split);
    return detail::last_error();
}

// The one-row residual readout (launch_residual_read) on the split schedule where admitted, else launch_residual_read.
inline Error launch_residual_read_split(std::span<const ConstRows> previous, ConstRows current, ConstRows queries,
                                        std::span<const MutableRows> outputs, unsigned width, unsigned max_rows,
                                        float epsilon, const SplitScratch& split, Stream stream) {
    TransitionArgs args{};
    if (bind_residual_read(args.mix, previous, current, queries, outputs, width, max_rows, epsilon) &&
        split_admits(args, split))
        return launch_transition_split(args, split, stream);
    return launch_residual_read(previous, current, queries, outputs, width, max_rows, epsilon, stream);
}

// Make the incumbent readout descriptor, then bind each query's wide BF16
// RMS epilogue (on the split schedule where `split` holds scratch and split_admits). A narrow row has a different standalone RMS reduction. current holds 1..max_rows rows of width
// (a prefill chunk binds its rows: one block per row, the same per-row bits).
inline std::optional<Error> try_launch_residual_read_norm(
    std::span<const ConstRows> previous, ConstRows current, ConstRows queries, std::span<const MutableRows> raw,
    std::span<const MutableRows> normalized, std::span<const std::uint16_t* const> gains,
    unsigned width, float read_epsilon, float norm_epsilon, Stream stream, unsigned max_rows = 1U,
    const SplitScratch& split = {}) {
    if (width <= detail::kTransitionNormLanes || current.empty() || current.size() % width != 0U ||
        current.size() / width > std::min(max_rows, detail::kGridLimit) || previous.empty() ||
        normalized.size() != raw.size() || gains.size() != raw.size()) return std::nullopt;
    TransitionArgs args{};
    if (!bind_residual_read(args.mix, previous, current, queries, raw, width, max_rows, read_epsilon))
        return std::nullopt;
    args.norm_epsilon = norm_epsilon;
    for (std::size_t q = 0; q < raw.size(); ++q) {
        if (normalized[q].size() != current.size()) return std::nullopt;
        args.norm[q] = {gains[q], normalized[q].data()};
    }
    if (!hip_transition_admits(args)) return std::nullopt;
    // A one-row decode transition takes the split schedule when the caller passes its scratch (the same bits).
    const auto status = split_admits(args, split) ? launch_transition_split(args, split, stream)
                                                  : launch_transition(args, stream);
    if (status == hipSuccess) {
        exec::record_fusion_site(exec::FusionSite::read_norm);
        exec::record_fusion_site(exec::FusionSite::read_norm_queries, raw.size());
    }
    return status;
}

}  // namespace strix::core::residual_mix
