#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <chrono>
#include "gemma4/contracts/g4_types.hpp"

namespace strix::gemma4::eagle {

namespace host_detail {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("eagle: " + message);
}
inline bool finite_bits(float x) { return (bit_cast<std::uint32_t>(x) & 0x7f800000U) != 0x7f800000U; }
inline void finite(std::span<const float> values, const char* what) {
    for (const float x : values) require(finite_bits(x), std::string("nonfinite ") + what);
}
}  // namespace host_detail

}  // namespace strix::gemma4::eagle
