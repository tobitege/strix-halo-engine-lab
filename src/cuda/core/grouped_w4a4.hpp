#pragma once
// CUDA launchers of the grouped W4A4 expert projection (contract: moe_core/grouped_w4a4.hpp; body: arch/sm120/grouped_w4a4.cuh,
// compiled into native images in strix_cuda_core_fp4). A missing matching image gives cudaErrorNotSupported.
#include <cuda_runtime.h>

#include <cstdint>

#include "moe_core/grouped_w4a4.hpp"
#include "moe_core/grouped_mxfp8.hpp"
#include "strix/weight/formats/microscaled.hpp"

namespace strix::cuda::core::grouped_w4a4 {

// cudaErrorInvalidValue when the arguments are not admitted (moe_core::grouped_w4a4::fits / fits_image). `rule` is the group
// scale rule of moe_core/nvfp4_act_rule.hpp (default nearest@1).
cudaError_t quantize(const moe_core::grouped_w4a4::QuantizeArgs<float>& args, cudaStream_t stream,
                     moe_core::grouped_w4a4::ScaleRule rule = moe_core::grouped_w4a4::ScaleRule::nearest);
cudaError_t quantize(const moe_core::grouped_w4a4::QuantizeArgs<std::uint16_t>& args, cudaStream_t stream,
                     moe_core::grouped_w4a4::ScaleRule rule = moe_core::grouped_w4a4::ScaleRule::nearest);
// NVFP4 weights only; the caller admits each tile with moe_core::grouped_w4a4::fits_tile.
cudaError_t launch(const moe_core::grouped_w4a4::Args& args, cudaStream_t stream);

// The block-scaled MMA ISA shares the native image admission of the W4A4 family.
bool native_mxfp8_supported();
cudaError_t launch_mxfp8(const ::strix::moe_core::grouped_microscaled::Args&, cudaStream_t);

// MXFP8 weights and activations. A supplied activated plane selects the
// fused gate-up epilogue. Weights remain in their checkpoint byte layout.
cudaError_t quantize_mxfp8(const moe_core::grouped_w4a4::QuantizeArgs<float>& args, cudaStream_t stream);
cudaError_t launch_mxfp8_image(const moe_core::grouped_w4a4::Args& args, cudaStream_t stream);

// Small-M plan-driven decode / verify path (moe_core/expert_small_m.hpp; bodies: arch/sm120 launch_small_m of grouped_w4a4.cuh
// and grouped_mxfp8.cuh). The dispatch calls small_m_gate, then (unless the gate-up epilogue stored the activation) its
// activation over the padded rows, then small_m_down, then its combine over the arena's combine rows / weights / FP32 rows.
struct SmallMArgs {
    bool mxfp8{};
    const unsigned* ids{};                 // rows x top_k routed expert ids (route buffers)
    unsigned rows{}, top_k{}, experts{}, hidden{}, intermediate{};
    const std::uint32_t* csr_combine_rows{};  // CSR [token][expert asc] -> grouped row (route weights source)
    const float* csr_weights{};               // CSR grouped row -> route weight
    const unsigned* failure{};
    const ::strix::weight::microscaled::PackedMatrix* matrices{};  // device ExpertWeights {gate_up, down} x experts (stride 2)
    std::uint8_t* arena{};                 // moe_core::expert_small_m::layout(rows, ...) at a 256-byte aligned base
    const float* input{};                  // rows x hidden FP32 token rows
    std::uint8_t* token_image{};           // NVFP4: rows x hidden one-term image (Workspace::nvfp4)
    moe_core::grouped_w4a4::ScaleRule rule{moe_core::grouped_w4a4::ScaleRule::nearest};
    // Gate-up epilogue (softcapped SwiGLU; NVFP4: BF16 activation rows in the arena, MXFP8 with a 64-output tile: the down
    // projection's quantized image): both caps finite and positive.
    float gate_cap{}, up_cap{};
};
// small_m_gate: the tile plan, one prologue launch (sorted-row map, token quantization, NVFP4 gate-up and down descriptors
// or the MXFP8 expert table), then the gate-up projection; small_m_down reads the prologue's descriptors, so it follows
// small_m_gate of the same arguments on the same stream.
// Sets *fused when the gate-up stored the activation (NVFP4: BF16 rows; MXFP8: the quantized image, and small_m_down then
// skips its quantizer; STRIX_CUDA_MOE_MXFP8_GATE_QUANTIZE=1 opts in): no activation launch needed.
inline constexpr char kMxfp8GateQuantizeEnv[] = "STRIX_CUDA_MOE_MXFP8_GATE_QUANTIZE";
cudaError_t small_m_gate(const SmallMArgs& args, bool* fused, cudaStream_t stream);
cudaError_t small_m_down(const SmallMArgs& args, cudaStream_t stream);
// Plan and prologue, followed by two projections with quantizing and weighted-combine epilogues.
// The workspace must include expert_small_m::layout(..., true)'s arrival counters.
cudaError_t small_m_fused(const SmallMArgs& args, float* output, cudaStream_t stream);

}  // namespace strix::cuda::core::grouped_w4a4
