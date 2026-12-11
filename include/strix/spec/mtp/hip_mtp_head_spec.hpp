#pragma once

#include "strix/hc_split_geometry.hpp"
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/spec/mtp/hip_mtp_resources.hpp"

#include <cstdint>
#include <span>
#include <string_view>

namespace strix {

// Per-family draft forms of a fast draft chain: each true family runs its draft-only fast kernels, each false one
// the exact teacher kernels. all() is the canonical full fast chain (the multi-session batch and prime rows need it).
// hyper is the one-row draft HC form; hyper_rows the multi-row / multi-session / prompt-priming HC draft kernels.
// Both are instantiated per entry of the core HC geometry list (strix/hc_split_geometry.hpp); all() needs both.
struct HipMtpDraftForms {
    bool fusion=false,attention=false,hyper=false,moe=false,hyper_rows=false;
    [[nodiscard]] constexpr bool all() const noexcept {return fusion && attention && hyper && hyper_rows && moe;}
    [[nodiscard]] constexpr bool any() const noexcept {return fusion || attention || hyper || moe;}
};

// The model dimensions the draft families depend on.
struct HipMtpDraftShape {
    std::uint64_t hidden=0,moe_intermediate=0,shared_intermediate=0,experts=0,top_k=0,hc_count=0,hc_lowrank=0,
        attention_heads=0,head_dim=0;
};

// fusion: launch_hip_mtp_input_fusion_draft takes hidden/hc from the request at run time; its preflight admits
//   32 <= hidden <= 4096, hidden % 32 == 0, hc in {2,4} (row-blocked kernels at hc 4, otherwise the generic wave).
// attention: launch_hip_mtp_sparse_attention_draft is run-time shaped; its draft Q8 GEMVs need hidden and
//   heads*head_dim multiples of 32 (the score/tail variants fall back to the incumbent kernels themselves).
// hyper / hyper_rows: the one-row and the row / batch draft HC kernels (split-K projection + lane-chain output),
//   instantiated as geometry traits for every entry of hc_split::kGeometries (flash-next 2560 x 4 x 320,
//   Qwen4 2048 x 4 x 256); other triples run the exact teacher HC mix.
// moe: the fast MoE geometry table, with the shared expert as wide as a routed one.
[[nodiscard]] constexpr HipMtpDraftForms hip_mtp_draft_forms_for(const HipMtpDraftShape& s) noexcept {
    constexpr std::uint64_t u32=0xffffffffULL;
    HipMtpDraftForms f;
    f.fusion=s.hidden>=32U && s.hidden<=4096U && s.hidden%32U==0U && (s.hc_count==2U || s.hc_count==4U);
    f.attention=s.hidden && s.hidden%32U==0U && s.attention_heads && s.attention_heads<=u32 && s.head_dim &&
        s.head_dim<=u32 && (s.attention_heads*s.head_dim)%32U==0U;
    f.hyper_rows=hc_split::admits(s.hidden,s.hc_count,s.hc_lowrank);
    f.hyper=f.hyper_rows;
    f.moe=s.hidden<=u32 && s.moe_intermediate<=u32 && s.experts<=u32 && s.top_k<=u32 &&
        s.shared_intermediate==s.moe_intermediate &&
        hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{static_cast<std::uint32_t>(s.hidden),
            static_cast<std::uint32_t>(s.moe_intermediate),static_cast<std::uint32_t>(s.experts),static_cast<std::uint32_t>(s.top_k)});
    return f;
}

[[nodiscard]] inline HipMtpDraftShape hip_mtp_draft_shape(const ModelContract& m) noexcept {
    return {m.hidden_size,m.moe_intermediate_size,m.shared_expert_intermediate_size,m.num_experts,m.num_experts_per_token,
        m.hc_count,m.hc_lowrank,m.attention_heads,m.head_dim};
}

// The sidecar adapter resolves model tensors and verifies its native geometry.
// Device ownership, draft advancement and target settlement use the common runtime.
struct HipMtpHeadSpec {
    std::span<const MtpDraftPlanStep,11U> steps;
    std::string_view cost_engine;
    MtpNativeTensorViews (*bind_tensors)(const ModelManifest& sidecar, const ModelRuntimeBinding& sidecar_runtime,
        const ModelManifest& target, const ModelRuntimeBinding& target_runtime, const MtpSharedTargetBinding&);
    void (*validate_rotary)(const ModelContract&, bool require_device_payload);
    void (*validate_fast_moe)(const ModelContract&);
    void (*validate_fast_hyper_mix)(const ModelContract&);
    // Which draft-only fast kernel families this geometry admits. A family that is not admitted runs its exact
    // teacher kernels inside a requested fast draft chain (proposals only; verification and every emitted token
    // are unchanged), announced by one receipt line.
    HipMtpDraftForms (*draft_forms)(const ModelContract&);
};

[[nodiscard]] const HipMtpHeadSpec& hip_mtp_sidecar_head_spec() noexcept;

}  // namespace strix
