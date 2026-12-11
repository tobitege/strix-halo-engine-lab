#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include "gemma4/contracts/g4_types.hpp"

namespace strix::gemma4::eagle::mtp {

namespace host_detail {
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("mtp: " + message);
}
inline bool finite_bits(float x) { return (bit_cast<std::uint32_t>(x) & 0x7f800000U) != 0x7f800000U; }
inline void finite(std::span<const float> v, const char* what) {
    for (const float x : v) require(finite_bits(x), std::string("nonfinite ") + what);
}

inline std::uint32_t mtp_format_check(WeightFormat f) {
    require(f == WeightFormat::bf16 || f == WeightFormat::q8_0 || f == WeightFormat::f32, "matrix format");
    return 0;
}
}  // namespace host_detail

}  // namespace strix::gemma4::eagle::mtp
