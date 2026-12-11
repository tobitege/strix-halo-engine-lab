#pragma once

#include <cstdint>

namespace strix::exec {

// Maximum physical rows in one cohort forward. Native workspace admission may narrow it.
inline constexpr std::uint32_t kCohortTableMaxRows = 1024U;
inline constexpr std::uint32_t kWideVerifyMaxRows = 512U;

}  // namespace strix::exec
