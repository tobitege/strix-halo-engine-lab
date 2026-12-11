#pragma once
#include "hip_decode_options.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/serve/json.hpp"

namespace strix::decode_cli {
inline bool moe_route_bf16_profile_owned(const Options& o) {
    const auto* row = o.product_profile.find("moe_route_bf16");
    return !o.prefill_moe_route_bf16_requested.has_value() && row &&
        (row->status == qwen::profile::Status::set || row->status == qwen::profile::Status::unqualified ||
         row->status == qwen::profile::Status::provisional);
}
// BF16 route storage and pruning both need the certified DA16 merge+commit tail. GSQ owners: BF16 storage only
// (gsq_storage), written by the GSQ FP16 WMMA down and read by the base ordered merge; pruning stays DA16-only.
template<class Environment>
inline std::string_view moe_da16_route_refusal(const Options& o, const Environment& env, bool gsq, bool hip_fp16,
    bool allow_single_owner = false, bool gsq_storage = false) {
    if (!hip_fp16) return "HIP FP16 prefill required; CUDA is unsupported";
    if (gsq && !gsq_storage) return "GSQ writers are unsupported";
    const auto pair = numerical_profile_pair(o);
    if (!numerical_profile_fast_prefill(pair.prefill) || !(pair.fast_components & kFastPrefillMoe) ||
        !o.known_prefix_window || !o.known_prefix_full_rows || !o.known_prefix_expert_union ||
        o.known_prefix_prefill_rows < 16U || o.known_prefix_prefill_rows % 8U || !o.disabled_prefill_features.empty())
        return "full-row known-prefix fast FP16 MoE prefill required; decode and known-rows are unsupported";
    // Single-prompt MTP consumes the same tiled prefill owner. Route storage is
    // local to that owner; neither the predictor nor the verifier reads it.
    const bool single_owner = allow_single_owner &&
        (mtp_single_prompt_cli(o) || (pinned_http_single_route(o) && (!o.mtp.enabled || mtp_tiled_prompt(o)) &&
            !o.prefix_cache && !o.prefix_batch_cert && o.mtp.cohort.empty() && o.mtp.copy_wide_rows.empty() &&
            !o.rtx_state_import && o.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row));
    if (((o.mtp.enabled || o.mtp.supplied || o.http_serve) && !single_owner) || !o.mtp.cohort.empty() || o.http_batch ||
        !o.serving_prefix_files.empty() || o.serving_concurrency != 1U || o.serving_tensor_cohort_rows != 1U ||
        o.serving_prefill_rows || o.prompt_lookup || o.prefix_cache_host_bytes || o.prefix_cache_roundtrip ||
        !o.session_load.empty() || !o.session_save.empty() || o.session_tiled_suffix ||
        o.session_live_control || o.session_management_requested || !o.mtp.copy_wide_rows.empty() ||
        (single_owner && (!o.prefix_cache_dir.empty() || !o.session_then_prompt.empty() || o.session_mtp_fixed)))
        return "MTP, nested, serving, cache and session routes are unsupported";
    for (const auto rows : o.known_prefix_ladder_tail_rows)
        if (rows < 16U || rows % 8U) return "known-rows tail writers are unsupported";
    for (const auto rows : o.known_prefix_tail_rows)
        if (rows < 16U || rows % 8U) return "known-rows tail writers are unsupported";
    if (o.rotary.mode() != RotaryMode::native && o.rotary.mode() != RotaryMode::yarn)
        return "native or YaRN rotary required";
    const auto require = [&](const char* name, std::string_view expected) {
        const auto it = env.find(name); return it == env.end() || std::string_view(it->second) == expected;
    };
    if (gsq) {
        const auto it = env.find("STRIX_GSQ_PREFILL_F16");
        if (it != env.end() && std::string_view(it->second).starts_with('0'))
            return "GSQ route storage requires the GSQ FP16 WMMA down (STRIX_GSQ_PREFILL_F16=0 keeps the A8 forms)";
        if (const auto i8 = env.find("STRIX_PREFILL_MOE_ROUTE_I8"); i8 != env.end() && std::string_view(i8->second) == "1")
            return "GSQ route storage has no I8 plane (DA16 writer only)";
        return {};
    }
    if (!require("STRIX_QPF2K_MOE_DA16", "1") || !require("STRIX_QPF2K_MOE_ROUTE", "14") ||
        !require("STRIX_QPF2K_MOE_MC", "1") || !require("STRIX_QPF2K_MOE", "0") ||
        !require("STRIX_QPF2K_MOE_SMALL", "0") || !require("STRIX_INTPREFILL_MOE_TUNE", "82"))
        return "requires DA16=1, ROUTE=14, MC=1, core=0, SMALL=0 and tune=82 (effective 80/82/88); other writers/readers unsupported";
    return {};
}

// Candidate storage arithmetic is resolved after the ordinary prefill owner, before device setup.
template<class Environment>
inline void resolve_moe_route_bf16(Options& o, const Environment& env, bool gsq, bool hip_fp16, std::string& error) {
    const auto value = [&](const char* name) -> std::string_view {
        const auto it = env.find(name); return it == env.end() ? std::string_view{} : it->second;
    };
    const auto requested = value("STRIX_QPF2K_MOE_ROUTE_BF16");
    const bool on = o.prefill_moe_route_bf16_requested.value_or(!requested.empty() && requested.front() != '0');
    o.prefill_moe_route_bf16 = false;
    auto& reason = o.prefill_moe_route_bf16_reason;
    reason = "off";
    if (!on) return;
    if (o.product_profile_requested == qwen::profile::Name::standard) {
        reason = "exact profile";
        return;
    }
    if (o.baseline || value("STRIX_BASELINE") == "1") {
        reason = "baseline"; return;
    }
    if (value("STRIX_QPF2K_DEFAULTS").starts_with('0')) { reason = "STRIX_QPF2K_DEFAULTS=0"; return; }
    // An explicit FAST/TURBO tier gives both entry points the same single-prompt admission.
    // In the implicit preset the native option keeps its established opt-in.
    const auto tier = o.product_profile_requested;
    const bool explicit_fast_tier = tier == qwen::profile::Name::fast || tier == qwen::profile::Name::turbo;
    const bool single_owner = explicit_fast_tier || o.prefill_moe_route_bf16_requested == true;
    if (const auto refusal = moe_da16_route_refusal(o, env, gsq, hip_fp16, single_owner, true); !refusal.empty()) {
        reason = refusal;
        error = "MoE route BF16 candidate declined: " + reason;
        return;
    }
    o.prefill_moe_route_bf16 = true;
    reason = gsq ? "candidate; needs qualification; GSQ FP16 WMMA down and ordered scalar merge" :
        "candidate; needs qualification; DA16 certificate 80/82/88 and ordered scalar/vector merge/commit";
}
// Expert formats with a compact BF16 slot-image writer on the K-quant prompt envelope: gate/up Q4_K|Q5_K, down
// Q4_K|Q5_K|Q6_K in every MoE layer (an H32 IQ4_NL triplet keeps its FP32 image).
inline bool moe_kquant_route_writer_supported(const ModelManifest& manifest) {
    bool down = false, formats = true;
    for (const auto& t : manifest.tensors) {
        if (t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight"))
            formats = formats && (t.ggml_type == 12U || t.ggml_type == 13U);
        if (t.name.ends_with(".ffn_down_exps.weight")) {
            down = true;
            formats = formats && (t.ggml_type == 12U || t.ggml_type == 13U || t.ggml_type == 14U);
        }
    }
    return down && formats;
}
// The same moe_route_bf16 request (native option, STRIX_QPF2K_MOE_ROUTE_BF16 or the tier's profile row) on the
// capability prompt route: when the K-quant prompt envelope owns the prompt MoE, its down writes the BF16
// slot image and its ordered merge reads it (kFastPrefillMoeKQuantRoute16), for either operand. The
// envelope only runs in FAST/TURBO, so EXACT never reaches this storage. Returns true when admitted.
template<class Environment>
inline bool resolve_moe_kquant_route16(Options& o, const Environment& env, const ModelManifest& manifest) {
    o.prompt_moe_components &= ~kFastPrefillMoeKQuantRoute16;
    const auto value = [&](const char* name) -> std::string_view {
        const auto it = env.find(name); return it == env.end() ? std::string_view{} : it->second;
    };
    const auto requested = value("STRIX_QPF2K_MOE_ROUTE_BF16");
    const bool on = o.prefill_moe_route_bf16_requested.value_or(!requested.empty() && requested.front() != '0');
    if (!on || o.prefill_moe_route_bf16) return false;
    const auto tier = o.product_profile.profile;
    if (tier != qwen::profile::Name::fast && tier != qwen::profile::Name::turbo) return false;
    if (o.baseline || value("STRIX_BASELINE") == "1" || value("STRIX_QPF2K_DEFAULTS").starts_with('0')) return false;
    if (!(o.prompt_moe_components & kFastPrefillMoeKQuant)) return false;
    if (value("STRIX_PREFILL_MOE_ROUTE_I8") == "1" || !moe_kquant_route_writer_supported(manifest)) return false;
    if (o.prompt_moe_w4a4) {   // the resolved W4A4 body owns the prompt MoE and writes FP32 slot dots (resolve_prompt_moe_w4a4)
        o.prefill_moe_route_bf16_reason = "W4A4 body owns the prompt MoE";
        return false;
    }
    o.prompt_moe_components |= kFastPrefillMoeKQuantRoute16;
    o.prefill_moe_route_bf16_reason =
        "candidate; needs qualification; K-quant prompt envelope BF16 slot image and ordered scalar merge";
    return true;
}
inline void moe_route_bf16_capabilities(serve::Json& out, const Options& o) {
    const bool kquant = (o.prompt_moe_components & kFastPrefillMoeKQuantRoute16) != 0U;
    out.set("prefill_moe_route_bf16", serve::Json(serve::Json::Object{
        {"supported", o.prefill_moe_route_bf16 || kquant}, {"effective", o.prefill_moe_route_bf16 || kquant},
        {"default", false}, {"qualification", "candidate"},
        {"writer", kquant ? "kquant-prompt-envelope" : o.prefill_moe_route_bf16 ? "da16-or-gsq" : "none"},
        {"reason", o.prefill_moe_route_bf16_reason}}));
}
} // namespace strix::decode_cli
