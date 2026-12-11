#pragma once

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::core::iu4r_a8 {

// H256 basis, signed A8 with a single scale per block, and existing signed
// IU4 weights with one FP16 scale per K64. Accumulate in int32 within K64.
inline constexpr std::string_view kIdentity = "iu4r-h256-a8-g64-v1";
inline constexpr float kCodeMax = 127.0F;

inline bool requested(std::string_view value) {
    if (value.empty() || value == "0") return false;
    if (value == "1") return true;
    throw std::invalid_argument("STRIX_IU4R_A8 expects 0 or 1");
}

#if defined(__HIPCC__)
#define STRIX_IU4R_A8_HD __host__ __device__
#else
#define STRIX_IU4R_A8_HD
#endif

// Global K16 tile to its H256 scale index inside a whole-H256 staging pass.
STRIX_IU4R_A8_HD constexpr unsigned scale_block(unsigned k_tile, unsigned stage_inputs) {
    return (k_tile % (stage_inputs / 16U)) / 16U;
}

// Four signed nibbles in the low half of successive bytes. Multiplication
// replicates each sign to bits 4..7 of its own byte without a cross-byte carry.
STRIX_IU4R_A8_HD constexpr std::uint32_t expand_even(std::uint32_t nibbles) {
    constexpr std::uint32_t low = 0x0F0F0F0FU;
    constexpr std::uint32_t sign = 0x08080808U;
    return (nibbles & low) | ((nibbles & sign) * 31U);
}

struct ActivationWords { std::uint32_t even, odd; };

STRIX_IU4R_A8_HD constexpr ActivationWords pack_activation(const std::int8_t (&q)[8]) {
    ActivationWords words{};
    for (unsigned j = 0; j < 4U; ++j) {
        words.even |= std::uint32_t{static_cast<std::uint8_t>(q[2U * j])} << (8U * j);
        words.odd |= std::uint32_t{static_cast<std::uint8_t>(q[2U * j + 1U])} << (8U * j);
    }
    return words;
}

#undef STRIX_IU4R_A8_HD

}  // namespace strix::core::iu4r_a8
