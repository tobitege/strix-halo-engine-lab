#pragma once

#include "strix/device/launch_geometry.hpp"

namespace strix::moe_core::microscaled_r1::pipe {

inline constexpr unsigned kWarp = 32U;
inline constexpr unsigned kGateWarps = 4U;
inline constexpr unsigned kDownColumns = 2U;

constexpr unsigned gate_blocks(unsigned intermediate) { return (intermediate - 1U) / kGateWarps + 1U; }
constexpr unsigned down_blocks(unsigned hidden) { return (hidden - 1U) / kDownColumns + 1U; }

// TopK: the bound model's moe top_k (one gate-up slot row of CTAs per route, one down-combine warp per route).
template <unsigned TopK>
constexpr device::LaunchGeometry gate_up_launch(unsigned intermediate) {
    return {{gate_blocks(intermediate), TopK, 1}, {kGateWarps * kWarp, 1, 1}, 0};
}
template <unsigned TopK>
constexpr device::LaunchGeometry down_combine_launch(unsigned hidden) {
    return {{down_blocks(hidden), 1, 1}, {TopK * kWarp, 1, 1}, 0};
}

// The source lane holds four adjacent scale bytes in one aligned word.
struct ScaleWord {
    static constexpr unsigned kBytes = 4U;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned lane(unsigned scale) { return scale / kBytes; }

#if defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned shift(unsigned scale) { return (scale % kBytes) * 8U; }
};

}  // namespace strix::moe_core::microscaled_r1::pipe
