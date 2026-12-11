#pragma once

#include "strix/moe/wave_rows.hpp"
#include "strix/weight/decoder_format.hpp"

#include <cstdint>

namespace strix::moe {

// Keep loader admission and launch admission on the same ordered reduction form.
// Checkpoint tags are translated here only at the GGUF boundary; the kind set itself has one home
// (moe_core::moe_wave_rows_kinds / moe_wave_rows_triplet in strix/moe/wave_rows.hpp).
[[nodiscard]] constexpr std::uint32_t wave_rows_gguf_tag(weight::DecoderFormat format) noexcept {
    using F = weight::DecoderFormat;
    switch (format) {
    case F::q5_1: return 1U << 7U;
    case F::q8_0: return 1U << 8U;
    case F::q4_k: return 1U << 12U;
    case F::q5_k: return 1U << 13U;
    case F::q6_k: return 1U << 14U;
    default: return 0U;
    }
}

[[nodiscard]] constexpr bool wave_rows_kinds(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return moe_core::moe_wave_rows_kinds(gate, up, down);
}

}  // namespace strix::moe
