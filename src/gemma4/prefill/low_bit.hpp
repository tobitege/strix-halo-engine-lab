#pragma once

#include "core/iu4a4_rot.hpp"
#include "core/lowprec_hip/q8_a8_geometry.hpp"
#include "gemma4/contracts/g4_types.hpp"
#include "strix/lowprec/capability.hpp"

#include <stdexcept>
#include <string_view>

namespace strix::gemma4::prefill {

enum class LowBit { off, q8_a8, iu4a4 };

inline constexpr char low_bit_lever[] = "prefill_low_bit";
inline constexpr char low_bit_switch[] = "STRIX_G4_PREFILL_LOW_BIT";

[[nodiscard]] inline LowBit parse_low_bit(std::string_view value) {
    if (value.empty() || value == "off" || value == "0") return LowBit::off;
    if (value == "q8_a8") return LowBit::q8_a8;
    if (value == "iu4a4") return LowBit::iu4a4;
    throw std::invalid_argument("STRIX_G4_PREFILL_LOW_BIT must be off, q8_a8 or iu4a4");
}

[[nodiscard]] constexpr std::string_view low_bit_identity(LowBit mode) {
    switch (mode) {
        case LowBit::off: return {};
        case LowBit::q8_a8: return "dense-a8-v1";
        case LowBit::iu4a4: return core::iu4a4_rot::kIdentity;
    }
    return {};
}

[[nodiscard]] constexpr bool low_bit_device(LowBit mode, lowprec::DeviceCaps caps, bool rdna3_layout) {
    if (mode == LowBit::off || !rdna3_layout || caps.family != lowprec::InstructionFamily::rdna_wmma)
        return false;
    return caps.supports(mode == LowBit::q8_a8 ? lowprec::MatrixClass::iu8 : lowprec::MatrixClass::iu4);
}

[[nodiscard]] constexpr LowBit low_bit_linear(LowBit mode, LinearView matrix, unsigned rows) {
    if (mode == LowBit::off || !matrix.data || rows < 16U || matrix.outputs == 0U)
        return LowBit::off;
    if (mode == LowBit::q8_a8) {
        if (matrix.format == WeightFormat::q8_0 && q8_rows::dense_a8_prefill_width(matrix.inputs) &&
            matrix.row_bytes == std::size_t(matrix.inputs / 32U) * 34U)
            return mode;
    } else if (matrix.format != WeightFormat::exl3_mul1 &&
               core::iu4a4_rot::dense_shape(matrix.inputs, matrix.outputs)) {
        return mode;
    }
    return LowBit::off;
}

}  // namespace strix::gemma4::prefill
