#pragma once
// Host-only attention scheduling policies of the CUDA core (no CUDA headers: engine option structs include this).
// Contracts: see attention.hpp attention_prefill_flash.
#include <cstdint>

namespace strix::cuda_core {

// FlashPipe = shared-memory pipeline of the K/V tiles only (scheduling): every pipe gives the SAME bits.
enum class FlashPipe : std::uint8_t { pad2 = 0, swz3 = 1 };
// An explicit experimental override of the causal D128 prepared prompt pipeline.
[[nodiscard]] constexpr bool prepared_flash_swz4_eligible(bool enabled, std::uint32_t rows,
                                                          bool device_position, bool bidirectional) noexcept {
    return enabled && rows >= 128U && !device_position && !bidirectional;
}

// FlashTail = wave-tail split of the flash grid (scheduling only, SAME bits).
enum class FlashTail : std::uint8_t { off = 0, split = 1 };

// Contiguous BF16 decode/verify schedule. The default retains the historical
// per-position MMA layout and its environment-controlled 4/8-row CTA.
enum class PreparedDecodeLanes { legacy, four_rows, packed_queries };

}  // namespace strix::cuda_core
