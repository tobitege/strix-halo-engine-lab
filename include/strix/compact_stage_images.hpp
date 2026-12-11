#pragma once

#include "strix/compact_prefill_storage.hpp"
#include "strix/env_flags.hpp"
#include "strix/qpf2k_defaults.hpp"
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include "strix/levers.hpp"

namespace strix {

// An exact storage policy, independent of the prefill numerical identity.
constexpr bool compact_stage_images_requested(const char* value) noexcept {
    return !value || value[0] != '0';
}
inline bool compact_stage_images_enabled() {
    static const bool enabled = compact_stage_images_requested(::strix::levers::raw("STRIX_QPF2K_COMPACT_IMAGES")) &&
        compact_stage_images_requested(::strix::levers::raw("STRIX_QPF2K_DEFAULTS")) &&
        !(::strix::levers::raw("STRIX_BASELINE") && std::string_view(::strix::levers::raw("STRIX_BASELINE")) == "1");
    return enabled && !qpf2k::baseline;
}

// The input storage policy is on unless set to 0 (Qwen4 EXACT native identity, logits and tokens). Unset follows
// the build: a binary without the BF16 storage form keeps the incumbent route instead of refusing a default.
constexpr bool compact_qsa_inputs_requested(const char* value, bool built = kCompactPrefillStorage) noexcept {
    return value ? value[0] != '0' : built;
}
inline bool compact_qsa_inputs_enabled() {
    static const bool enabled = [] {
        const char* const baseline = envcfg::lookup_unrecorded("STRIX_BASELINE");
        return compact_qsa_inputs_requested(envcfg::lookup_unrecorded("STRIX_QPF2K_COMPACT_INPUTS")) &&
            compact_stage_images_requested(envcfg::lookup_unrecorded("STRIX_QPF2K_DEFAULTS")) &&
            !(baseline && std::string_view(baseline) == "1");
    }();
    return enabled && !qpf2k::baseline;
}
// Plan-time admission of the QSA input storage lever (built = this binary's capability; tests pass both values).
inline CompactPrefillAdmission compact_qsa_inputs_admission(bool built = kCompactPrefillStorage) {
    return compact_prefill_admission(compact_qsa_inputs_enabled(), built);
}
inline void require_compact_qsa_inputs_admitted(CompactPrefillAdmission admission) {
    if (admission == CompactPrefillAdmission::refused_build)
        throw std::invalid_argument(std::string("STRIX_QPF2K_COMPACT_INPUTS=1 needs a build with ") + kCompactPrefillStorageOption);
}

// Store the upper bits of an ALREADY rounded FP32 result. Do not use a hardware
// BF16 cast or round again: neither may replace the producer's NaN payload rules.
constexpr std::uint16_t compact_rounded_bits(std::uint32_t bits) noexcept {
    return static_cast<std::uint16_t>(bits >> 16U);
}
constexpr std::uint32_t widen_compact_bits(std::uint16_t bits) noexcept {
    return static_cast<std::uint32_t>(bits) << 16U;
}

} // namespace strix
