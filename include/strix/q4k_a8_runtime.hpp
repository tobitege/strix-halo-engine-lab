#pragma once

// Run-time selection of the Q4K A8G32 runtime (STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME).
//
// Every HIP runtime build compiles the A8 kernels (STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME). The switch selects them at
// launch: "1" on, "0" off, unset = the build's default, STRIX_Q4K_A8_RUNTIME_DEFAULT (the CMake option
// STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME, OFF unless requested). With the switch off every A8 entry refuses with the
// message it gave when the capability was not built, so the OFF route is the one the OFF build ran.

#include "strix/env_flags.hpp"

#include <stdexcept>

#ifndef STRIX_Q4K_A8_RUNTIME_DEFAULT
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
#define STRIX_Q4K_A8_RUNTIME_DEFAULT 1  // host tests that define the capability by hand
#else
#define STRIX_Q4K_A8_RUNTIME_DEFAULT 0
#endif
#endif

namespace strix {

#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
inline constexpr bool kNativeH32PromptRuntimeBuilt = true;
#else
inline constexpr bool kNativeH32PromptRuntimeBuilt = false;
#endif

// The native H32 FP16 prompt path uses the same built HIP runtime, with no A8 arithmetic.
[[nodiscard]] constexpr bool kquant_prompt_runtime_admitted(bool native_h32, bool a8_enabled) noexcept {
    return native_h32 || a8_enabled;
}

[[nodiscard]] inline bool q4k_a8_runtime_enabled() {
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
    static const bool enabled = envcfg::flag("STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME", STRIX_Q4K_A8_RUNTIME_DEFAULT != 0);
    return enabled;
#else
    return false;
#endif
}

// Throws `what` (std::invalid_argument) unless the A8 runtime is selected.
inline void require_q4k_a8_runtime(const char* what) {
    if (!q4k_a8_runtime_enabled()) throw std::invalid_argument(what);
}

}  // namespace strix
