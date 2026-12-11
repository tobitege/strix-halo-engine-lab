#pragma once

// A BF16 MMA3 rows projection with its row-local neighbours as ONE launch (visit cut, exec/row_epilogue_plan.hpp): a
// prologue trait computes the activation the tile reads (the sigmoid gate of an output projection) and a tail trait
// consumes the stored rows per output channel (the post convolution of a decode window with its tape store, history
// commit and residual add). The tile keeps the rows kernel's K chains and warp fold (dense_mma.cu, mma_dot); the
// prologue and the tail run the inline functions of their separate launches, so every stored byte is the split
// chain's. Host-compilable (admission only); the launch is in dense_mma.cu.
#include "../visit_barrier.cuh"
#include "core/residual_mix.hpp"
#include "core/short_convolution.hpp"
#include "strix/core/rows.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strix::cuda_core {

// One CTA of the rows tile holds 8 * NT rows of sixteen outputs (NT = 1..4, the separate projection's choice by
// rows): the tail owns every row of its channels up to the short-row limit.
inline constexpr unsigned kBf16TailMaxRows = 32U;
// The persistent two-phase kernel keeps the one-tile CTA.
inline constexpr unsigned kBf16TailReadNormMaxRows = 8U;

struct Bf16GatedTailRows {
    // Projection: output[row][out] = round(W[out][in] . gate(attended[row], gate_logits[row])), the store of the
    // separate BF16 round pass (weight::scalar_float::bf16_round).
    const std::uint16_t* weights = nullptr;
    std::uint32_t in = 0, out = 0, rows = 0;
    const float* attended = nullptr;     // [rows][in] FP32 rows, or null with attended_image
    const float* gate_logits = nullptr;  // [rows][in]
    float* output = nullptr;             // [rows][out]
    // Tail: the decode window convolution of `output` over plan.channels == out channels.
    core::ShortConvolution plan{};
    const float* taps = nullptr;      // [plan.taps][out]
    float* history = nullptr;         // [plan.taps - 1][out]
    float* tape = nullptr;            // [rows][out] or null: receives `output`
    float* tail_output = nullptr;     // [rows][out]: the convolved rows, or their sum with `residual`
    const float* residual = nullptr;  // [rows][out] or null; may be tail_output itself
    bool convolution_first = false;   // operand order of the residual add
    bool round_sum = false;           // the add's own BF16 round
    bool round_convolution = false;   // the convolution's rounded store (the only form bound: must be true)
    const std::uint16_t* attended_image = nullptr;  // [rows][in] BF16 image of the attended rows, in place of `attended`
};

namespace detail {

[[nodiscard]] inline bool tail_ranges_disjoint(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    if (!a || !b || a_bytes == 0U || b_bytes == 0U) return true;
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x + a_bytes <= y || y + b_bytes <= x;
}

}  // namespace detail

// Shape, alignment and aliasing of the one-launch form. A CTA finishes its channels while the others still read the
// projection's operands, so nothing the tail writes may share a byte with an operand another CTA reads; within a
// channel the tail reads each element before it stores it, so `residual` may be `tail_output` itself.
[[nodiscard]] inline bool bf16_gated_tail_rows_admits(const Bf16GatedTailRows& a) {
    const auto aligned = [](const void* p, std::uintptr_t bytes) {
        return p && reinterpret_cast<std::uintptr_t>(p) % bytes == 0U;
    };
    if ((a.attended != nullptr) == (a.attended_image != nullptr) || !a.round_convolution) return false;
    const void* const gate_input = a.attended ? static_cast<const void*>(a.attended) : a.attended_image;
    // The image form reads its eight elements and logits as 16-byte loads.
    if (!aligned(a.weights, 16U) || !aligned(gate_input, a.attended ? alignof(float) : 16U) ||
        !aligned(a.gate_logits, a.attended ? alignof(float) : 16U) ||
        !aligned(a.output, alignof(float)) || !aligned(a.taps, alignof(float)) ||
        !aligned(a.tail_output, alignof(float)) || (a.tape && !aligned(a.tape, alignof(float))) ||
        (a.residual && !aligned(a.residual, alignof(float))))
        return false;
    if (a.rows < 2U || a.rows > kBf16TailMaxRows || a.in == 0U || a.in % core::rows::kBlockIn != 0U || a.out == 0U ||
        a.out % core::rows::kTileOut != 0U)
        return false;
    if (!core::valid_short_convolution_plan(a.plan) || a.plan.channels != a.out || a.plan.dynamic_groups != 0U ||
        (a.plan.taps > 1U && !aligned(a.history, alignof(float))))
        return false;
    const std::size_t in_bytes = std::size_t{a.rows} * a.in * sizeof(float);
    const std::size_t out_bytes = std::size_t{a.rows} * a.out * sizeof(float);
    const std::size_t history_bytes = (a.plan.taps - 1U) * std::size_t{a.out} * sizeof(float);
    const std::size_t taps_bytes = a.plan.taps * std::size_t{a.out} * sizeof(float);
    const std::size_t weight_bytes = std::size_t{a.out} * a.in * sizeof(std::uint16_t);
    struct Range {
        const void* data;
        std::size_t bytes;
    };
    const Range reads[] = {{a.weights, weight_bytes},
                           {gate_input, a.attended ? in_bytes : in_bytes / 2U},
                           {a.gate_logits, in_bytes},
                           {a.taps, taps_bytes}};
    const Range writes[] = {{a.output, out_bytes}, {a.history, history_bytes}, {a.tape, out_bytes},
                            {a.tail_output, out_bytes}};
    for (const auto& write : writes) {
        for (const auto& read : reads)
            if (!detail::tail_ranges_disjoint(write.data, write.bytes, read.data, read.bytes)) return false;
        for (const auto& other : writes)
            if (&other != &write && !detail::tail_ranges_disjoint(write.data, write.bytes, other.data, other.bytes))
                return false;
        if (write.data != a.tail_output &&
            !detail::tail_ranges_disjoint(write.data, write.bytes, a.residual, out_bytes))
            return false;
    }
    return a.residual == nullptr || a.residual == a.tail_output ||
           detail::tail_ranges_disjoint(a.tail_output, out_bytes, a.residual, out_bytes);
}

// Second phase of a persistent visit kernel (exec::plan_persistent_visits): after every CTA finished the projection
// and its tail, one grid barrier (cuda/core/visit_barrier.cuh, the ordering a launch boundary gives), then the row-grid
// bank readout + layer-input RMSNorm of the next site (cuda/core/mix_cuda_read_norm.cuh: the same body text, CTA r
// owns row r), which may read the rows the tail stored.
struct Bf16TailReadNorm {
    core::residual_mix::TransitionArgs transition{};
    // visit_barrier::ClearingWords of one barrier: two 64-bit device words of this stream, 8-byte aligned, zero
    // before the first launch. The launch tags its counts with its own epoch (visit_barrier::next_epoch).
    unsigned long long* barrier = nullptr;
};

[[nodiscard]] inline bool bf16_tail_read_norm_admits(const Bf16GatedTailRows& a, const Bf16TailReadNorm& phase) {
    return bf16_gated_tail_rows_admits(a) && a.rows <= kBf16TailReadNormMaxRows && phase.barrier != nullptr &&
           reinterpret_cast<std::uintptr_t>(phase.barrier) % alignof(unsigned long long) == 0U &&
           core::residual_mix::read_norm_rows_admits(phase.transition) && phase.transition.mix.rows == a.rows &&
           phase.transition.mix.rows <= a.out / core::rows::kTileOut;
}

void release_persistent_visit(const void* barrier) noexcept;

#if defined(__CUDACC__)
// cudaErrorInvalidValue: not admitted, nothing enqueued.
cudaError_t dense_bf16_mma3_rows_gated_tail(const Bf16GatedTailRows& rows, cudaStream_t stream);
// The same launch with the read + norm phase behind a grid barrier. cudaErrorNotSupported: the device cannot hold
// every CTA of the grid at once (the barrier's precondition), nothing enqueued: the caller runs the two launches.
// Also cudaErrorNotSupported when another stream's barrier words own the process's barrier kernels
// (visit_barrier::claim: the first words to launch; released by release_persistent_visit).
cudaError_t dense_bf16_mma3_rows_gated_tail_read_norm(const Bf16GatedTailRows& rows, const Bf16TailReadNorm& phase,
                                                      cudaStream_t stream);
#endif

}  // namespace strix::cuda_core
