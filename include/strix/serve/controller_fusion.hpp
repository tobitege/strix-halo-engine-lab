#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"

namespace strix::serve {

enum class ResidentCudaControllerBand { off, all, rows17_to32, rows33_to64, rows65_to128, verify_to512 };

inline constexpr unsigned kCudaControllerMinRows = 17U;
inline constexpr unsigned kCudaControllerMaxRows = 128U;
inline constexpr auto kCudaControllerControl = "STRIX_SERVE_CUDA_CONTROLLER_SPLIT_K";
inline constexpr auto kCudaControllerIdentity = "resident-cuda-controller-split-k@2";

[[nodiscard]] inline ResidentCudaControllerBand resident_cuda_controller_band() {
    return static_cast<ResidentCudaControllerBand>(
        envcfg::choice(kCudaControllerControl, {"0", "1", "32", "64", "128"}, 0));
}

[[nodiscard]] constexpr bool cuda_controller_band_admits(ResidentCudaControllerBand band, unsigned rows) {
    if (band == ResidentCudaControllerBand::verify_to512)
        return rows >= kCudaControllerMinRows && rows <= exec::kWideVerifyMaxRows;
    if (rows < kCudaControllerMinRows || rows > kCudaControllerMaxRows) return false;
    if (band == ResidentCudaControllerBand::all) return true;
    if (rows <= 32U) return band == ResidentCudaControllerBand::rows17_to32;
    if (rows <= 64U) return band == ResidentCudaControllerBand::rows33_to64;
    return band == ResidentCudaControllerBand::rows65_to128;
}

[[nodiscard]] inline bool controller_fusion_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDUAL_CONTROLLER_FUSED", true, EnvFlagMatch::exact);
    return enabled;
}

// Lever "hip.controller-row-tile" (bitwise schedule; explicit opt-in pending its device identity and timing receipt):
// the HIP fused controller runs rows in tiles of 2 / 4 / 8 (core/controller_block_plan.hpp resolved_row_tile), loading
// each block's weights once per tile. Unset, "1" or any other value keeps the per-row launches (the incumbent default).
inline constexpr auto kHipControllerRowTileControl = "STRIX_HIP_CONTROLLER_ROW_TILE";
[[nodiscard]] constexpr unsigned hip_controller_row_tile_of(int choice) noexcept {
    return choice <= 0 || choice > 3 ? 1U : 1U << static_cast<unsigned>(choice);
}
[[nodiscard]] inline unsigned hip_controller_row_tile() {
    static const unsigned tile =
        hip_controller_row_tile_of(envcfg::choice(kHipControllerRowTileControl, {"1", "2", "4", "8"}, 0));
    return tile;
}

// Test a wider grid for the two-launch R1 controller.
[[nodiscard]] inline bool hip_controller_widen_one_row() {
    static const bool enabled = envcfg::flag("STRIX_HIP_CONTROLLER_R1_WIDE", false, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve
