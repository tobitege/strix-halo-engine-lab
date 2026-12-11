#pragma once
// Fused low-rank controller (HIP, decode rows) in place of the six launches of enqueue_low_rank_controller (readout,
// operand-norm pair, down projection, gate pair, pointwise controller, final norm): a down launch over (kDownBlocks, rows)
// and a gate launch over (width / kGateOutputs, rows) (core/controller_block_plan.hpp). Every value is produced by the
// arithmetic of the launch it replaces, so the stored rows are the same bits:
// - readout (residual_mix::mix, normalized banks): per bank a lane chain dot = fmaf(query[i], x[i], dot) over
//   i = t + 256 k, the 256-lane LDS halving tree, score = sum * (1 / sqrt(width)); max, expf, running denominator, divide
//   in bank order; message = fmaf(p1, x1, fmaf(p0, x0, 0)), FP32 unrounded. Where the caller has the message already
//   (a residual bank batch row) the readout is skipped and the message rows are read;
// - operand norms (residual_mix normalize_pair): ops::norm::rmsnorm_row_regs with BankNorm on the raw row and on the
//   message, BF16-rounded, kept as FP32 operand rows in LDS;
// - down projection (dense_linear tight rows): output o on one wave, lane L takes the 16-value chunks L, L + 32, ... of
//   the 2 * width operand, each chunk's values in ascending order as acc = acc + w * x (separate multiply and add), the
//   xor butterfly 16..1, the sum rounded to BF16 (the latent);
// - gate pair (dense_linear grouped tight rows, K = 64): the same chunk body, so only lanes 0..3 of the 32-lane form
//   hold a chain and lanes 4..31 hold +0: the butterfly yields ((q0 + 0) + (q2 + 0)) + ((q1 + 0) + (q3 + 0)) (adding the
//   zero partners turns a -0 chain into +0). Here eight outputs share a wave, four lanes each, and the last two
//   butterfly levels (xor 2, xor 1) run inside each four-lane group: the same sums;
// - controller (core::controller_mix) on those FP32 sums, the raw row and the message;
// - final norm: ops::norm::rmsnorm_row_regs with Bf16ScaleSqrtDivTraits (what rmsnorm_strided_kernel runs per row).
// Row-tile form (enqueue's row_tile, controller_block_plan.hpp resolved_row_tile): the same bodies' per-row steps over
// the rows of a tile, each block's weights loaded once per tile instead of once per row.
// Every down block recomputes its row's message and operand rows (the same values) and stores eight latents (wave w of
// block b: latent 8b + w); block 0 stores the readout message (banks form) and zeroes the row's ticket. Each gate block
// stores the controller values of its kGateOutputs positions; the last gate block of the row to take the ticket
// (device-scope fences around it) reads the whole controller row and runs the final norm. Which block that is changes
// no value.
// Compile with -ffp-contract=off like the launches it replaces; the multiply-add steps below are explicit anyway.
#if defined(__HIPCC__)

#include "core/controller_block_plan.hpp"
#include "core/dense_linear.hpp"
#include "core/residual_mix.hpp"
#include "core/weight_decode.hpp"
#include "ops/norm/norm_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/attn/group_indexer.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::controller_block {

namespace detail {

// The down blocks' prologue (readout, operand norms) synchronizes on LDS only (ops::norm::LdsBarrier): the down weights
// are loaded before it and stay in flight under it (a __syncthreads would wait for them at the first barrier). Its
// norms are BankNorm's with that barrier: the same tree, the same bits.
struct PrologueNorm : residual_mix::detail::BankNorm {
    template <unsigned L>
    __device__ static float reduce(float* shared, float part) {
        return ops::norm::lds_halving_sum<L, ops::norm::LdsBarrier>(shared, part);
    }
};
using PrologueBarrier = ops::norm::LdsBarrier;

// The row operands of a down block, loaded together before its down weights (load counters complete in issue order, so
// a load issued after the weights would wait for them): the two banks and the learned query (readout form) or the given
// message, and the raw row; element t + k * kThreads per thread.
template <unsigned Regs>
struct RowOperands {
    float x0[Regs], x1[Regs], learned[Regs], raw[Regs];
};

template <unsigned Regs>
__device__ __forceinline__ RowOperands<Regs> row_operands(const Args& a, std::size_t offset) {
    const unsigned t = threadIdx.x;
    RowOperands<Regs> r;
    const float* const first = (a.bank0 != nullptr ? a.bank0 : a.message) + offset;
#pragma unroll
    for (unsigned k = 0; k < Regs; ++k) {
        const unsigned i = t + k * kThreads;
        r.x0[k] = first[i];
        r.raw[k] = a.raw[offset + i];
        r.x1[k] = 0.0F;
        r.learned[k] = 0.0F;
    }
    if (a.bank0 != nullptr) {
#pragma unroll
        for (unsigned k = 0; k < Regs; ++k) {
            r.x1[k] = a.bank1[offset + t + k * kThreads];
            r.learned[k] = a.query[t + k * kThreads];
        }
    }
    return r;
}

// 1. The message row into message_row (LDS), from the banks (readout) or the given message row, and the raw row into
// raw_row (LDS, apart from message_row). Ends synchronized (LDS).
template <unsigned Regs>
__device__ __forceinline__ void message_row_of(const Args& a, const RowOperands<Regs>& r, float* message_row,
                                               float* raw_row, float* scratch_a, float* scratch_b) {
    constexpr unsigned width = kThreads * Regs;
    const unsigned t = threadIdx.x;
#pragma unroll
    for (unsigned k = 0; k < Regs; ++k) raw_row[t + k * kThreads] = r.raw[k];
    if (a.bank0 != nullptr) {
        float dot0 = 0.0F, dot1 = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < Regs; ++k) {
            dot0 = fmaf(r.learned[k], r.x0[k], dot0);
            dot1 = fmaf(r.learned[k], r.x1[k], dot1);
        }
        // Two lds_halving_sum<kThreads> trees side by side: s[l] = s[l] + s[l + h], h = 128 .. 1.
        scratch_a[t] = dot0;
        scratch_b[t] = dot1;
        PrologueBarrier::sync();
        for (unsigned h = kThreads / 2U; h > 0U; h >>= 1U) {
            if (t < h) {
                scratch_a[t] = scratch_a[t] + scratch_a[t + h];
                scratch_b[t] = scratch_b[t] + scratch_b[t + h];
            }
            PrologueBarrier::sync();
        }
        const float sum0 = scratch_a[0], sum1 = scratch_b[0];
        PrologueBarrier::sync();
        const float score_scale = 1.0F / ::strix::attn::group_pool::sqrt_rn(static_cast<float>(width));
        float p0 = sum0 * score_scale, p1 = sum1 * score_scale;
        const float maximum = fmaxf(p0, p1);
        p0 = expf(p0 - maximum);
        float denominator = 0.0F;
        denominator += p0;
        p1 = expf(p1 - maximum);
        denominator += p1;
        p0 /= denominator;
        p1 /= denominator;
#pragma unroll
        for (unsigned k = 0; k < Regs; ++k) {
            float value = 0.0F;
            value = fmaf(p0, r.x0[k], value);
            value = fmaf(p1, r.x1[k], value);
            message_row[t + k * kThreads] = value;
        }
    } else {
#pragma unroll
        for (unsigned k = 0; k < Regs; ++k) message_row[t + k * kThreads] = r.x0[k];
    }
    PrologueBarrier::sync();
}

// 2. Operand norms (BF16-rounded FP32 rows) of the raw row and the message row into stage[0, 2 width). Ends synchronized.
template <unsigned Regs>
__device__ __forceinline__ void operand_rows_of(const Args& a, const float* raw, const float* message_row, float* stage,
                                                float* scratch_a) {
    constexpr unsigned width = kThreads * Regs;
    ops::norm::rmsnorm_row_regs<PrologueNorm, kThreads, false, Regs>(scratch_a, raw, nullptr, nullptr, nullptr, true, width,
                                                                a.operand_epsilon, stage, 0, ops::norm::NoStore{});
    ops::norm::rmsnorm_row_regs<PrologueNorm, kThreads, false, Regs>(scratch_a, message_row, nullptr, nullptr, nullptr, true,
                                                                width, a.operand_epsilon, stage + width, 0,
                                                                ops::norm::NoStore{});
    PrologueBarrier::sync();

}

// One latent's down weights of a lane: chunks c = lane, lane + 32, ... of its 2 * width row (loaded before the
// prologue, which does not feed them).
template <unsigned Inputs>
struct DownWeights {
    static_assert(Inputs % (16U * 32U) == 0U);
    weight_decode::Chunk<weight_decode::Format::bf16> chunk[Inputs / (16U * 32U)];
    __device__ __forceinline__ DownWeights(const std::uint8_t* row, unsigned lane, bool active = true) {
        if (!active) return;
#pragma unroll
        for (unsigned j = 0; j < Inputs / (16U * 32U); ++j) chunk[j] = {row, (lane + 32U * j) * 16U};
    }
};

// One latent's lane chain of the down projection: chunks c = lane, lane + 32, ... of the 2 * width operand, each chunk's
// values in ascending order as acc = acc + w * x.
template <unsigned Inputs>
__device__ __forceinline__ float down_lane_chain(const DownWeights<Inputs>& weights, const float* stage, unsigned lane) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned j = 0; j < Inputs / (16U * 32U); ++j) {
        const float* const x = stage + (lane + 32U * j) * 16U;
#pragma unroll
        for (unsigned e = 0; e < 16U; ++e) acc = __fadd_rn(acc, __fmul_rn(weights.chunk[j].at(e), x[e]));
    }
    return acc;
}

// One gate output n of the pair on a four-lane group (member = lane & 3 holds chunk 16 * member of K = 64): every lane of
// the group ends with the two FP32 sums.
using GateChunk = weight_decode::Chunk<weight_decode::Format::bf16>;

// The forget / gain chunks of gate output n held by group member `member` (loaded once, reused by every row of a tile).
struct GateWeights {
    GateChunk forget, gain;
    __device__ __forceinline__ GateWeights(const Args& a, unsigned n, unsigned member)
        : forget(reinterpret_cast<const std::uint8_t*>(a.forget) + std::size_t{n} * kRank * 2U, 16U * member),
          gain(reinterpret_cast<const std::uint8_t*>(a.gain) + std::size_t{n} * kRank * 2U, 16U * member) {}
};

__device__ __forceinline__ void gate_pair_sums(const GateChunk& forget_chunk, const GateChunk& gain_chunk,
                                               const float (&lat)[16], float& forget, float& gain) {
    forget = 0.0F;
    gain = 0.0F;
#pragma unroll
    for (unsigned e = 0; e < 16U; ++e) {
        forget = __fadd_rn(forget, __fmul_rn(forget_chunk.at(e), lat[e]));
        gain = __fadd_rn(gain, __fmul_rn(gain_chunk.at(e), lat[e]));
    }
    // The 32-lane butterfly's levels 16, 8, 4 add the +0 of the idle lanes (one add of +0 equals the three).
    forget = __fadd_rn(forget, 0.0F);
    gain = __fadd_rn(gain, 0.0F);
    forget = forget + __shfl_xor(forget, 2, 32);
    gain = gain + __shfl_xor(gain, 2, 32);
    forget = forget + __shfl_xor(forget, 1, 32);
    gain = gain + __shfl_xor(gain, 1, 32);
}

__device__ __forceinline__ void gate_pair_sums(const Args& a, unsigned n, unsigned member, const float (&lat)[16],
                                               float& forget, float& gain) {
    const GateWeights weights(a, n, member);
    gate_pair_sums(weights.forget, weights.gain, lat, forget, gain);
}

// Launch 1 over (kDownBlocks, rows): the row's message and operand rows (recomputed by every block), then one
// latent per wave. `block` is the block's index among the row's down blocks; a non-null `publish` (one-launch form) is
// counted once by the block after its latents are visible device-wide.
template <unsigned Regs, unsigned Latents = kThreads / 32U>
__device__ __forceinline__ void controller_down_body(const Args& a, unsigned block, unsigned* publish) {
    constexpr unsigned width = kThreads * Regs;
    constexpr unsigned inputs = 2U * width;  // down K
    constexpr unsigned groups = kThreads / 32U;
    static_assert(Latents <= groups && kRank % Latents == 0U);

    __shared__ float message_row[width];
    __shared__ float stage[2U * width];  // operand rows [raw | message]
    // The raw row waits in the message half of stage: the raw norm reads it into registers before its tree and stores
    // the first half; the message norm stores the second half after its own tree.
    float* const raw_row = stage + width;
    __shared__ float scratch_a[kThreads], scratch_b[kThreads];

    const unsigned t = threadIdx.x, lane = t & 31U, wave = t >> 5U, row = blockIdx.y;
    const std::size_t offset = std::size_t{row} * width;
    const SplitRows out = split_rows(a);
    const unsigned o = block * Latents + wave % Latents;
    // Row operands, then the down weights (in flight under the LDS-only prologue).
    const RowOperands<Regs> operands = row_operands<Regs>(a, offset);
    const DownWeights<inputs> weights(reinterpret_cast<const std::uint8_t*>(a.down) + std::size_t{o} * inputs * 2U,
                                      lane, wave < Latents);

    message_row_of<Regs>(a, operands, message_row, raw_row, scratch_a, scratch_b);
    if (block == 0U) {
        if (a.bank0 != nullptr) {
#pragma unroll
            for (unsigned k = 0; k < Regs; ++k) out.message[offset + t + k * kThreads] = message_row[t + k * kThreads];
        }
        if (t == 0U) out.ticket[row] = 0U;
    }
    operand_rows_of<Regs>(a, raw_row, message_row, stage, scratch_a);

    // Narrow blocks are used only by the two-launch schedule. All waves help with the prologue.
    if constexpr (Latents < groups)
        if (wave >= Latents) return;
    const float sum = dense_linear::wave_sum32(down_lane_chain<inputs>(weights, stage, lane));
    if (lane == 0U) out.latent[std::size_t{row} * kRank + o] = ::strix::attn::group_indexer::bf16_round(sum);
    if (publish != nullptr) {
        __threadfence();
        __syncthreads();
        if (t == 0U) atomicAdd(publish, 1U);
    }
}

// Launch 2 over (width / kGateOutputs, rows): kGateOutputs gate pairs and their controller values per block;
// the row's last block to take the ticket (the one that reads `last_ticket`) runs the final norm over the whole
// controller row. `block` is the block's index among the row's gate blocks; `reset` returns the ticket to zero.
template <unsigned Regs, unsigned Outputs = kGateOutputs>
__device__ __forceinline__ void controller_gate_body(const Args& a, unsigned block, unsigned* ticket,
                                                     unsigned last_ticket, bool reset) {
    constexpr unsigned width = kThreads * Regs;
    constexpr unsigned groups = kThreads / 32U;
    static_assert(Outputs % (8U * groups) == 0U && width % Outputs == 0U);

    __shared__ float scratch_a[kThreads];
    __shared__ bool last;

    const unsigned t = threadIdx.x, lane = t & 31U, wave = t >> 5U, row = blockIdx.y;
    const std::size_t offset = std::size_t{row} * width;
    const SplitRows out = split_rows(a);
    const float* const raw = a.raw + offset;
    const float* const message = (a.bank0 != nullptr ? out.message : a.message) + offset;

    const unsigned member = lane & 3U, group = lane >> 2U;
    float lat[16];
#pragma unroll
    for (unsigned e = 0; e < 16U; ++e) lat[e] = out.latent[std::size_t{row} * kRank + 16U * member + e];
#pragma unroll
    for (unsigned step = 0; step < Outputs / (8U * groups); ++step) {
        const unsigned n = block * Outputs + step * 8U * groups + 8U * wave + group;
        float forget = 0.0F, gain = 0.0F;
        gate_pair_sums(a, n, member, lat, forget, gain);
        if (member == 0U) out.controlled[offset + n] = ::strix::core::controller_mix(raw[n], message[n], forget, gain);
    }
    // Publish this block's controller values (device-scope fences around the ticket): the last block of the row sees
    // every block's.
    __threadfence();
    __syncthreads();
    if (t == 0U) {
        last = atomicAdd(ticket, 1U) == last_ticket;
        if (last && reset) atomicExch(ticket, 0U);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    ops::norm::rmsnorm_row_regs<ops::norm::Bf16ScaleSqrtDivTraits, kThreads, false, Regs>(
        scratch_a, out.controlled + offset, nullptr, nullptr, a.scale, 0, width, a.norm_epsilon, a.output + offset,
        offset, ops::norm::NoStore{});
}

// Row-tile form of launch 1 over (kDownBlocks, row_tiles(rows, tile)): the block's eight latents' down weights are
// loaded once, then every row of its tile runs controller_down_body's per-row steps in ascending row order (the next
// row's operands are loaded after the previous row's chains; the LDS rows are reused behind one barrier).
template <unsigned Regs>
__device__ __forceinline__ void controller_down_tile_body(const Args& a, unsigned block, unsigned tile) {
    constexpr unsigned width = kThreads * Regs;
    constexpr unsigned inputs = 2U * width;
    constexpr unsigned groups = kThreads / 32U;
    static_assert(kDownBlocks * groups == kRank);

    __shared__ float message_row[width];
    __shared__ float stage[2U * width];
    float* const raw_row = stage + width;
    __shared__ float scratch_a[kThreads], scratch_b[kThreads];

    const unsigned t = threadIdx.x, lane = t & 31U, wave = t >> 5U;
    const unsigned first = tile_first_row(tile, blockIdx.y), count = tile_row_count(a.rows, tile, blockIdx.y);
    const SplitRows out = split_rows(a);
    const unsigned o = block * groups + wave;
    RowOperands<Regs> operands = row_operands<Regs>(a, std::size_t{first} * width);
    const DownWeights<inputs> weights(reinterpret_cast<const std::uint8_t*>(a.down) + std::size_t{o} * inputs * 2U, lane);

    for (unsigned i = 0; i < count; ++i) {
        const unsigned row = first + i;
        const std::size_t offset = std::size_t{row} * width;
        if (i != 0U) {
            PrologueBarrier::sync();  // every wave's chains of the previous row have read stage
            operands = row_operands<Regs>(a, offset);
        }
        message_row_of<Regs>(a, operands, message_row, raw_row, scratch_a, scratch_b);
        if (block == 0U) {
            if (a.bank0 != nullptr) {
#pragma unroll
                for (unsigned k = 0; k < Regs; ++k)
                    out.message[offset + t + k * kThreads] = message_row[t + k * kThreads];
            }
            if (t == 0U) out.ticket[row] = 0U;
        }
        operand_rows_of<Regs>(a, raw_row, message_row, stage, scratch_a);
        const float sum = dense_linear::wave_sum32(down_lane_chain<inputs>(weights, stage, lane));
        if (lane == 0U) out.latent[std::size_t{row} * kRank + o] = ::strix::attn::group_indexer::bf16_round(sum);
    }
}

// Row-tile form of launch 2 over (width / kGateOutputs, row_tiles(rows, tile)): the block's forget / gain chunks are
// loaded once, then every row of its tile stores its kGateOutputs controller values (controller_gate_body's per-row
// sums). One ticket per row as in the per-row form: the block that takes a row's last ticket runs that row's final norm.
template <unsigned Regs>
__device__ __forceinline__ void controller_gate_tile_body(const Args& a, unsigned block, unsigned tile) {
    constexpr unsigned width = kThreads * Regs;
    constexpr unsigned groups = kThreads / 32U;
    constexpr unsigned steps = kGateOutputs / (8U * groups);
    static_assert(kGateOutputs % (8U * groups) == 0U);
    static_assert(kMaxRowTile <= kThreads);

    __shared__ float scratch_a[kThreads];
    __shared__ bool last[kMaxRowTile];

    const unsigned t = threadIdx.x, lane = t & 31U, wave = t >> 5U;
    const unsigned first = tile_first_row(tile, blockIdx.y), count = tile_row_count(a.rows, tile, blockIdx.y);
    const SplitRows out = split_rows(a);
    const float* const messages = a.bank0 != nullptr ? out.message : a.message;

    const unsigned member = lane & 3U, group = lane >> 2U;
    GateChunk forget_w[steps], gain_w[steps];
#pragma unroll
    for (unsigned step = 0; step < steps; ++step) {
        const GateWeights w(a, block * kGateOutputs + step * 8U * groups + 8U * wave + group, member);
        forget_w[step] = w.forget;
        gain_w[step] = w.gain;
    }
    for (unsigned i = 0; i < count; ++i) {
        const unsigned row = first + i;
        const std::size_t offset = std::size_t{row} * width;
        float lat[16];
#pragma unroll
        for (unsigned e = 0; e < 16U; ++e) lat[e] = out.latent[std::size_t{row} * kRank + 16U * member + e];
#pragma unroll
        for (unsigned step = 0; step < steps; ++step) {
            const unsigned n = block * kGateOutputs + step * 8U * groups + 8U * wave + group;
            float forget = 0.0F, gain = 0.0F;
            gate_pair_sums(forget_w[step], gain_w[step], lat, forget, gain);
            if (member == 0U)
                out.controlled[offset + n] = ::strix::core::controller_mix(a.raw[offset + n], messages[offset + n],
                                                                           forget, gain);
        }
    }
    __threadfence();
    __syncthreads();
    if (t < count) last[t] = atomicAdd(out.ticket + first + t, 1U) == gridDim.x - 1U;
    __syncthreads();
    bool fenced = false;
    for (unsigned i = 0; i < count; ++i) {
        if (!last[i]) continue;
        if (fenced) {
            __syncthreads();  // the previous final norm is done with scratch_a
        } else {
            __threadfence();
            fenced = true;
        }
        const std::size_t offset = std::size_t{first + i} * width;
        ops::norm::rmsnorm_row_regs<ops::norm::Bf16ScaleSqrtDivTraits, kThreads, false, Regs>(
            scratch_a, out.controlled + offset, nullptr, nullptr, a.scale, 0, width, a.norm_epsilon, a.output + offset,
            offset, ops::norm::NoStore{});
    }
}

template <unsigned Regs>
__global__ __launch_bounds__(kThreads) void controller_down_tile_kernel(Args a, unsigned tile) {
    controller_down_tile_body<Regs>(a, blockIdx.x, tile);
}

template <unsigned Regs>
__global__ __launch_bounds__(kThreads) void controller_gate_tile_kernel(Args a, unsigned tile) {
    controller_gate_tile_body<Regs>(a, blockIdx.x, tile);
}

template <unsigned Regs, unsigned Latents = kThreads / 32U>
__global__ __launch_bounds__(kThreads) void controller_output_projection_kernel(Args a) {
    controller_down_body<Regs, Latents>(a, blockIdx.x, nullptr);
}

template <unsigned Regs, unsigned Outputs = kGateOutputs>
__global__ __launch_bounds__(kThreads) void controller_gate_kernel(Args a) {
    controller_gate_body<Regs, Outputs>(a, blockIdx.x, split_rows(a).ticket + blockIdx.y, gridDim.x - 1U, false);
}

// One-launch form (one row, blockIdx.z = stream; controller_block_plan.hpp one_launch_admits): blocks
// [0, kDownBlocks) run the down body and count on the stream's counter, the rest wait for those kDownBlocks counts
// (acquire), then run the gate body counting on the same word; the last returns it to zero. Same bodies, same bits.
template <unsigned Regs>
__global__ __launch_bounds__(kThreads) void controller_site_kernel(Streams s, unsigned* counters) {
    const Args& a = s.args[blockIdx.z];
    unsigned* const counter = counters + blockIdx.z;
    if (blockIdx.x < kDownBlocks) {
        controller_down_body<Regs>(a, blockIdx.x, counter);
        return;
    }
    // The wait relies on in-order dispatch of the lower linear block indices (the down blocks of this z come first);
    // the grid is tiny (3 x (kDown + width / kGate) blocks), so every block is co-resident on gfx1151. An aborted or
    // faulted launch can leave a counter nonzero: the next site launch would then skip this wait (wrong bits, not a
    // hang); a launch fault is already fatal through check().
    // Bounded: a lost arrival traps (a reported launch fault) instead of hanging the kernel.
    if (threadIdx.x == 0U)
        for (unsigned spins = 0U;
             __hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < kDownBlocks; ++spins) {
            if (spins == (1U << 26U)) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    __syncthreads();
    __threadfence();
    const unsigned gates = a.width / kGateOutputs;
    controller_gate_body<Regs>(a, blockIdx.x - kDownBlocks, counter, kDownBlocks + gates - 1U, true);
}

}  // namespace detail

// The fused controllers of one row of s.count streams (a controller site) as one launch; each stream stores the values
// of its own enqueue. `counters`: s.count device words, zero before the launch and zero after it.
// hipErrorInvalidValue, nothing launched, where the streams are not admitted.
inline hipError_t enqueue_site(const Streams& s, unsigned* counters, hipStream_t stream,
                               unsigned row_limit = kMaxRows) {
    if (!one_launch_admits(s, counters, row_limit)) return hipErrorInvalidValue;
    const Args& a = s.args[0];
    switch (row_regs(a.width)) {
    case InstantiatedShape::regs:
        detail::controller_site_kernel<InstantiatedShape::regs><<<dim3(kDownBlocks + a.width / kGateOutputs, 1U, s.count), kThreads, 0,
                                             stream>>>(s, counters);
        break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

// The fused controller over a.rows rows (two launches). `row_tile` (explicit request, resolved_row_tile) above 1 runs the
// row-tile form: the same values, the weights loaded once per tile; 1 (or one row) keeps the per-row kernels.
// hipErrorInvalidValue, nothing launched, where the arguments are not admitted.
inline hipError_t enqueue(const Args& a, hipStream_t stream, unsigned row_limit = kMaxRows, unsigned row_tile = 1U,
                          bool widen_one_row = false) {
    if (!admits(a, row_limit)) return hipErrorInvalidValue;
    const unsigned tile = resolved_row_tile(a.rows, row_tile);
    switch (row_regs(a.width)) {
    case InstantiatedShape::regs: {
        if (widen_one_row && a.rows == 1U) {
            constexpr unsigned latents = 2U, outputs = 64U;
            detail::controller_output_projection_kernel<InstantiatedShape::regs, latents>
                <<<dim3(kRank / latents, 1U), kThreads, 0, stream>>>(a);
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) return status;
            detail::controller_gate_kernel<InstantiatedShape::regs, outputs>
                <<<dim3(a.width / outputs, 1U), kThreads, 0, stream>>>(a);
            break;
        }
        if (tile > 1U) {
            const unsigned tiles = row_tiles(a.rows, tile);
            detail::controller_down_tile_kernel<InstantiatedShape::regs>
                <<<dim3(kDownBlocks, tiles), kThreads, 0, stream>>>(a, tile);
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) return status;
            detail::controller_gate_tile_kernel<InstantiatedShape::regs>
                <<<dim3(a.width / kGateOutputs, tiles), kThreads, 0, stream>>>(a, tile);
            break;
        }
        detail::controller_output_projection_kernel<InstantiatedShape::regs><<<dim3(kDownBlocks, a.rows), kThreads, 0, stream>>>(a);
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) return status;
        detail::controller_gate_kernel<InstantiatedShape::regs><<<dim3(a.width / kGateOutputs, a.rows), kThreads, 0, stream>>>(a);
        break;
    }
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

}  // namespace strix::core::controller_block
#endif
