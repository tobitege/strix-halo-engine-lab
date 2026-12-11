#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

namespace strix::gemma4::dflash {

namespace host_detail {
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("dflash: " + message);
}

inline void finite(std::span<const float> values) {
    for (float x : values) require(std::isfinite(x), "nonfinite tensor or execution value");
}
}  // namespace host_detail

}  // namespace strix::gemma4::dflash
