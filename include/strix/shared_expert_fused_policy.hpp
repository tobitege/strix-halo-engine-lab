#pragma once
// Shape policy for the shared-expert Q8_0 virtual-T256 decode kernels
// (src/hip_shared_expert_launcher.hip). Host-only, SDK-free.
//
// Every output row is computed by exactly one 32-lane wave with the same
// lane->leaf mapping and the same DPP + legacy-tree reduction, whatever the
// number of rows packed into one block. RowsPerBlock only changes which
// block a wave lives in, so any choice made here is bitwise neutral; it is
// chosen to fill the GPU (40 CUs on gfx1151) when the grid is small.
#include <cstdint>

namespace strix::shared_expert_fused {

// 40 CUs x 8 blocks: below this the R=8 grid leaves CUs latency bound.
inline constexpr std::uint32_t kTargetBlocks = 320U;

inline constexpr std::uint32_t blocks_for(std::uint32_t outputs, std::uint32_t rows) {
    return outputs / rows + (outputs % rows != 0U ? 1U : 0U);
}

// Largest of {8, 4, 2} rows per block whose grid reaches kTargetBlocks; 2 otherwise.
inline constexpr std::uint32_t rows_per_block(std::uint32_t outputs) {
    if (blocks_for(outputs, 8U) >= kTargetBlocks) return 8U;
    if (blocks_for(outputs, 4U) >= kTargetBlocks) return 4U;
    return 2U;
}

// Gate and up in one launch over 2*I rows: both Q8_0 prefetch-eligible, no
// registered Q6P32 copy (that path owns those weights), K a multiple of 32.
inline constexpr bool fused_gate_up_eligible(bool enabled, bool gate_q8_prefetch, bool up_q8_prefetch,
                                             bool any_q6_copy, std::uint32_t width, std::uint32_t intermediate) {
    return enabled && gate_q8_prefetch && up_q8_prefetch && !any_q6_copy && width % 32U == 0U &&
           intermediate != 0U && intermediate <= 0x7fffffffU;
}

}  // namespace strix::shared_expert_fused
