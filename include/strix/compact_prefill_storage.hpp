#pragma once

// HIP builds provide both workspace forms. The BF16 routes are opt-in through
// STRIX_QPF2K_COMPACT_INPUTS and STRIX_GDN_PREFILL_BF16_WORKSPACE. Host-only
// builds provide the planning API without the HIP kernel forms.
#ifndef STRIX_HIP_COMPACT_PREFILL_STORAGE
#define STRIX_HIP_COMPACT_PREFILL_STORAGE 0
#endif

namespace strix {

inline constexpr bool kCompactPrefillStorage = STRIX_HIP_COMPACT_PREFILL_STORAGE != 0;

// Segment m of a compact-segment mask holds BF16 bits. Constant false without the build capability.
constexpr bool compact_prefill_segment(unsigned mask, unsigned m) noexcept {
    return kCompactPrefillStorage && ((mask >> m) & 1U) != 0U;
}

// Admission of one BF16 prefill workspace lever against the build capability. The plan resolves it before any launch
// is prepared, so a request the binary cannot serve is refused at plan time with the option named; an explicit request
// is never silently dropped to the FP32 form. Shared by the QSA (STRIX_QPF2K_COMPACT_INPUTS) and GDN
// (STRIX_GDN_PREFILL_BF16_WORKSPACE) levers.
enum class CompactPrefillAdmission : unsigned char { off, admitted, refused_build };

constexpr CompactPrefillAdmission compact_prefill_admission(bool requested, bool built = kCompactPrefillStorage) noexcept {
    return !requested ? CompactPrefillAdmission::off :
        built ? CompactPrefillAdmission::admitted : CompactPrefillAdmission::refused_build;
}
constexpr const char* compact_prefill_admission_name(CompactPrefillAdmission admission) noexcept {
    return admission == CompactPrefillAdmission::admitted ? "admitted" :
        admission == CompactPrefillAdmission::refused_build ? "refused_build" : "off";
}
inline constexpr const char* kCompactPrefillStorageOption = "-DSTRIX_ENABLE_HIP_RUNTIME=ON";

}  // namespace strix
