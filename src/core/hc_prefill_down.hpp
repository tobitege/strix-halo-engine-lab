#pragma once

#include "strix/known_prefill_limits.hpp"

#include <cstdint>
#include <limits>

namespace strix::core::hc {

inline constexpr char down_i8_identity[] = "hc-down-q8-a8-k32-v1";
inline constexpr unsigned down_i8_min_rows = 128U;
inline constexpr unsigned down_i8_wide_rows = 2048U;

struct DownPrefillPlan {
    unsigned tile_rows = 0;
    unsigned blocks = 0;
    unsigned last_rows = 0;
    constexpr explicit operator bool() const noexcept { return tile_rows != 0U; }
};

// The caller supplies the rows actually submitted, including partial prompt chunks.
// The norm producer must publish the K32 activation operand.
constexpr DownPrefillPlan select_down_prefill(unsigned rows, bool requested, bool bank_ready,
    bool publishes_codes, bool wmma_output) noexcept {
    if (!requested || !bank_ready || !publishes_codes || !wmma_output || rows < down_i8_min_rows ||
        rows > known_prefill_max_rows || rows % 8U)
        return {};
    const unsigned tile = rows < down_i8_wide_rows ? 16U : 32U;
    return {tile, 1U + (rows - 1U) / tile, 1U + (rows - 1U) % tile};
}

// K32 is both the Q8_0 weight scale granularity and the activation scale granularity.
// The two planes of the prepared weight bank are [K32 stage][output][32 codes]
// and [K32 stage][output] (one widened FP16 scale per block).
template <class G> struct DownI8Layout {
    static constexpr std::uint64_t blocks = std::uint64_t{G::rank} * G::stages;
    static constexpr std::uint64_t code_bytes = blocks * G::k_step;
    static constexpr std::uint64_t bank_bytes = code_bytes + blocks * sizeof(float);
    static constexpr std::uint64_t block(unsigned stage, unsigned output) noexcept {
        return std::uint64_t{stage} * G::rank + output;
    }
    static constexpr std::uint64_t activation_codes(unsigned rows) noexcept { return std::uint64_t{rows} * G::width; }
    static constexpr std::uint64_t activation_bytes(unsigned rows) noexcept {
        return activation_codes(rows) + std::uint64_t{rows} * G::stages * sizeof(float);
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HC_HD __host__ __device__
#else
#define STRIX_HC_HD
#endif

// Match the shared A8 convention for zero and tiny groups. The caller handles
// nonfinite groups before conversion and propagates a NaN scale through the dot.
STRIX_HC_HD constexpr float down_i8_scale(float amax) noexcept {
    constexpr float min_amax = std::numeric_limits<float>::min() * 127.0F;
    if (amax < min_amax) return 1.0F;
#if defined(__HIP_DEVICE_COMPILE__)
    return __fdiv_rn(amax, 127.0F);
#else
    return amax / 127.0F;
#endif
}

STRIX_HC_HD constexpr std::int8_t down_i8_code(float rounded) noexcept {
    return static_cast<std::int8_t>(rounded < -127.0F ? -127.0F : rounded > 127.0F ? 127.0F : rounded);
}
#undef STRIX_HC_HD

}  // namespace strix::core::hc
