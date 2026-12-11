#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"

namespace strix::lowprec {

inline constexpr profile::Lever kHipGroupedFp16Lever{
    .name = kHipGroupedFp16DecodeIdentity, .env = "STRIX_HIP_MOE_FP16", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, false, false, true}, .target = "1", .off = "0",
    .source = "Opt-in TURBO FP16 WMMA for the HIP gfx1151 N128 NVFP4 pretile. Pending Gate v2 and timing.",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kHipGroupedFp16DecodeIdentity}, {"2", kHipGroupedFp16PostDownIdentity}}},
    .omit_builtin_ladder = true,
};

// Explicit settings in the profile table are requests. Apply the tier and
// backend admission here so the CLI and server publish the same decline.
inline HipGroupedFp16 request_hip_grouped_fp16(profile::Resolution& resolution, std::string_view backend,
                                             std::ostream& receipt) {
    const auto entry = std::ranges::find_if(resolution.entries, [](const auto& row) {
        return row.lever->name == kHipGroupedFp16Lever.name;
    });
    if (entry == resolution.entries.end()) return HipGroupedFp16::off;
    const auto mode = entry->value == "1" ? HipGroupedFp16::preweighted :
                      entry->value == "2" ? HipGroupedFp16::postweighted : HipGroupedFp16::off;
    if (mode == HipGroupedFp16::off) {
        entry->value = "0";
        return mode;
    }
    const bool turbo = resolution.profile == profile::Name::turbo;
    if (turbo && backend == "hip") return mode;
    resolution.decline({std::string(kHipGroupedFp16Lever.name), entry->value, "0",
        turbo ? profile::DeclineOrigin::backend : profile::DeclineOrigin::resolver, {},
        turbo ? "requires HIP gfx1151" : "requires --profile turbo"}, receipt);
    entry->value = "0";
    return HipGroupedFp16::off;
}

// The 128-row FP16 prefill tile of the HIP pretile program (moe_core/hip_prefill_wide_tile.hpp). TURBO only and only
// beside STRIX_HIP_MOE_FP16 in either FP16 form (it re-schedules that program's prefill passes); default off.
inline constexpr std::string_view kHipPrefillMoeWideIdentity = "grouped-fp16-prefill-m128-v1";
inline constexpr profile::Lever kHipPrefillMoeWideLever{
    .name = kHipPrefillMoeWideIdentity, .env = "STRIX_HIP_PREFILL_MOE_WIDE", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, false, false, true}, .target = "1", .off = "0",
    .source = "Opt-in TURBO 128-row FP16 prefill MoE tile on gfx1151 (with STRIX_HIP_MOE_FP16). Pending correctness and timing.",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kHipPrefillMoeWideIdentity}}},
    .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true,
};

// Process verdict of the resolver; the device selector reads it (false until a front end admits the request).
inline bool& hip_prefill_moe_wide_admitted() {
    static bool admitted = false;
    return admitted;
}

// Admit STRIX_HIP_PREFILL_MOE_WIDE=1 only under TURBO, on HIP, with the FP16 pretile trait requested; else refuse it
// explicitly in the shared receipt.
inline bool request_hip_prefill_moe_wide(profile::Resolution& resolution, std::string_view backend,
                                         HipGroupedFp16 fp16, std::ostream& receipt) {
    const auto entry = std::ranges::find_if(resolution.entries, [](const auto& row) {
        return row.lever->name == kHipPrefillMoeWideLever.name && row.value == "1";
    });
    if (entry == resolution.entries.end()) return hip_prefill_moe_wide_admitted() = false;
    const bool turbo = resolution.profile == profile::Name::turbo;
    const char* reason = !turbo ? "requires --profile turbo" : backend != "hip" ? "requires HIP gfx1151"
                       : fp16 == HipGroupedFp16::off ? "requires STRIX_HIP_MOE_FP16=1" : nullptr;
    if (!reason) return hip_prefill_moe_wide_admitted() = true;
    resolution.decline({std::string(kHipPrefillMoeWideLever.name), "1", "0",
        turbo ? profile::DeclineOrigin::backend : profile::DeclineOrigin::resolver, {}, reason}, receipt);
    entry->value = "0";
    return hip_prefill_moe_wide_admitted() = false;
}

inline ExpertBatchDecodeCapability bind_hip_grouped_fp16(ExpertBatchDecodeCapability incumbent, HipGroupedFp16 requested,
                                                    std::string_view arch, std::ostream& receipt) {
    incumbent.hip_fp16 = hip_register_decode_capability(arch).register_wmma ? requested : HipGroupedFp16::off;
    if (requested != HipGroupedFp16::off && !incumbent.uses_hip_fp16())
        profile::record_decline({std::string(kHipGroupedFp16Lever.name), std::string(hip_grouped_fp16_value(requested)), "0",
            profile::DeclineOrigin::backend, {}, "requires HIP gfx1151"}, receipt);
    return incumbent;
}

}  // namespace strix::lowprec
