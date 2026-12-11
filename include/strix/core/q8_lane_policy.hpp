#pragma once
// Admission of the q8_rows lane-output form (backend-neutral rule; the kernel bodies live in the backend's q8_rows
// family). The lane form reads a step-ordered weight image (see strix/core/pack_residency.hpp); the VOPD form reads
// the Q8_0 rows in place. Both run the same reduction tree, so the choice never changes bits.
//
// Regimes:
//   * width % 512 == 0 and at least kMinOutputs outputs (one block per 64-output group; the 1280-output shared
//     gate/up launch, 20 blocks, is slower than the VOPD form);
//   * at least kMinRows rows per launch. Measured (served Qwen4 FAST C8, 16-row cohort windows, same binary, tokens
//     identical): VOPD 72.85 ms per round vs lane with resident images 78.32 ms and lane with the two-slot cache
//     90.08 ms. 32-row and wider launches (C16+ cohorts, prompt tiles, PLE batches) keep the lane form, unmeasured
//     against VOPD at those widths.
#include <cstdint>

namespace strix::core::q8_lane {

inline constexpr unsigned kMinOutputs = 2048U;  // STRIX_Q8_ROWS_LANE_MIN_OUTPUTS
inline constexpr unsigned kMinRows = 32U;       // STRIX_Q8_ROWS_LANE_MIN_ROWS (16 restores the lane form at 16 rows)

constexpr bool admits(bool enabled, unsigned rows, std::uint32_t width, std::uint32_t outputs, unsigned min_rows,
    unsigned min_outputs) noexcept {
    return enabled && rows >= min_rows && width % 512U == 0U && outputs >= min_outputs;
}

} // namespace strix::core::q8_lane
