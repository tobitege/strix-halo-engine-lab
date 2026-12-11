#pragma once

#include "inkling2_mini_moe_cuda_exact.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "moe_core/grouped_integer_projection.hpp"
#endif

#include "strix/env_flags.hpp"

namespace strix::inkling2 {

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Expert weight decode of the grouped tile (bitwise either way; RTX 4K prefill 730 -> 706 ms, expert tile 302 -> 281 ms).
// Default: the exponent-shift NVFP4 decode; STRIX_INK_MOE_SHIFT_DECODE=0 restores the reference decode.
inline moe_core::grouped_microscaled::Decode mini_cuda_moe_decode() {
    return env_flag_default_on("STRIX_INK_MOE_SHIFT_DECODE", EnvFlagMatch::first_character)
               ? moe_core::grouped_microscaled::Decode::shift : moe_core::grouped_microscaled::Decode::reference;
}

// Schedule of the grouped expert tile (bitwise either way: moe_core/grouped_tall_plan.hpp). Default: automatic (the tall
// slab schedule where it fits: 128-row CTAs, one weight decode per CTA and stage, cp.async ring, one barrier per stage);
// STRIX_INK_MOE_TALL=0 restores the staged K16 tile.
inline moe_core::grouped_microscaled::Schedule mini_cuda_moe_schedule() {
    return env_flag_default_on("STRIX_INK_MOE_TALL", EnvFlagMatch::first_character)
               ? moe_core::grouped_microscaled::Schedule::automatic : moe_core::grouped_microscaled::Schedule::staged;
}

// Config = MiniMoeNarrowConfig dispatches a narrow expert image (every layer NVFP4).
template <class Config = MiniMoeConfig>
inline cudaError_t enqueue_mini_cuda_resident_moe_decoded(
    moe_core::grouped_microscaled::Decode decode,
    unsigned physical_layer, unsigned rows, std::span<const float> input, std::span<const float> logits,
    std::span<const float> selection_bias, std::span<float> output, MiniMoeResidentRouteBuffers route,
    std::span<const MiniMoeExpert> matrices, moe_core::device_grouped::CsrTables csr,
    moe_core::device_grouped::Output planned, MiniMoeWorkspace workspace, cudaStream_t stream,
    moe::RouteTap* tap = nullptr,
    moe_core::grouped_w4a4::Activations activations = moe_core::grouped_w4a4::Activations::bf16,
    moe_core::grouped_microscaled::Schedule schedule = moe_core::grouped_microscaled::Schedule::automatic,
    bool fast_moe = false,
    moe_core::grouped_integer_projection::Override<Config> integer = {}, bool block_scaled_decode = false,
    bool narrow_decode_tiles = false, bool bf16_panel = false) {
    // Follow the existing FAST MoE admission. Exact and ordinary BF16
    // plans never enter the native MXFP8 arm.
    static const bool native_mxfp8 = env_flag_default_off("STRIX_CUDA_MOE_NATIVE_MXFP8");
    return mini_grouped::enqueue_resident<Config, MiniCudaMoeBackend>(
        physical_layer, rows, input, logits, selection_bias, output, route, matrices, csr, planned, workspace, stream,
        mini_grouped::LogitExtent::at_least, detail::MiniCudaRoute{physical_layer, tap},
        decode, activations, schedule, {},
        moe_core::grouped_microscaled::Form::bf16_tile,
        native_mxfp8 && fast_moe, integer, block_scaled_decode, {}, narrow_decode_tiles, bf16_panel);
}

#endif

}  // namespace strix::inkling2
