#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/attn/nvfp4_group_codec.hpp"
#include "strix/env_flags.hpp"
#include "strix/session/kv_precision.hpp"

namespace strix::serve {

[[nodiscard]] inline bool paged_nvfp4_identity(std::string_view form) {
    return form == kv::name(kv::Form::nvfp4_g16_paged) || form == kv::kNvfp4PagedRecipName;
}

// The paged16 identity a backend writes by default: the x / s writer (mae-v1) on every backend. The reciprocal-scale
// writer (mae-v2) is opt-in (--kv nvfp4-recip, or the wide serve preset) until its gate v2 and TURBO quality rows pass;
// the default flips in its own change. An explicit variant word keeps its own identity.
[[nodiscard]] inline std::string paged_nvfp4_default_form([[maybe_unused]] bool cuda) {
    return std::string(kv::name(kv::Form::nvfp4_g16_paged));
}

// Compact pages have their own arithmetic identity. Enable the candidate
// only after the backend has admitted an explicit paged NVFP4 request.
inline void resolve_resident_kv_layout(session::kv_precision::Resolution& kv, bool paged, bool cuda = false) {
    if (paged_nvfp4_identity(kv.form)) return;  // an explicit variant: its own writer, paged16 layout
    if (paged && kv.tier != profile::Name::standard && kv.precision == session::kv_precision::Precision::nvfp4 &&
        kv.source == session::kv_precision::Source::explicit_option &&
        envcfg::flag("STRIX_SERVE_KV_NVFP4_COMPACT", false, EnvFlagMatch::exact))
        kv.form = paged_nvfp4_default_form(cuda);
}

[[nodiscard]] inline kv::Form resident_nvfp4_form(const session::kv_precision::Resolution& resolution) {
    return paged_nvfp4_identity(resolution.form) ? kv::Form::nvfp4_g16_paged : kv::Form::nvfp4_g16_row;
}

// The K/V writer variant of a resolution (kv::Writer): the reciprocal-scale paged16 writer for mae-v2, the unit-scale
// E4M3 rows for kv-fp8-e4m3-unit-v1, the form's own writer otherwise.
[[nodiscard]] inline kv::Writer resident_kv_writer(const session::kv_precision::Resolution& resolution) {
    if (resolution.precision == session::kv_precision::Precision::nvfp4 && resolution.form == kv::kNvfp4PagedRecipName)
        return kv::Writer::nvfp4_recip;
    if (resolution.precision == session::kv_precision::Precision::fp8 && resolution.form == kv::kFp8UnitName)
        return kv::Writer::fp8_unit;
    return kv::Writer::standard;
}

// The writer rule of the paged16 NVFP4 layout for a resolution.
[[nodiscard]] inline attn::nvfp4_group::Rule resident_nvfp4_rule(const session::kv_precision::Resolution& resolution) {
    return resident_kv_writer(resolution) == kv::Writer::nvfp4_recip ? attn::nvfp4_group::Rule::reciprocal_scale
                                                                       : attn::nvfp4_group::Rule::mae_v1;
}

// Whether the fp8 KV is the unit-scale form (--kv fp8-e4m3, attn::kv_grouped_rows::Fp8Unit).
[[nodiscard]] inline bool resident_fp8_unit(const session::kv_precision::Resolution& resolution) {
    return resident_kv_writer(resolution) == kv::Writer::fp8_unit;
}

[[nodiscard]] inline std::string_view resident_kv_layout_name(
    const session::kv_precision::Resolution& resolution, bool paged) {
    if (!paged) return "linear";
    return resident_nvfp4_form(resolution) == kv::Form::nvfp4_g16_paged ? "paged16" : "paged128";
}

}  // namespace strix::serve
