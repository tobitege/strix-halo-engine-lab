#pragma once

#include "strix/env_flags.hpp"
#include "strix/lowprec/prefill_projection_selection.hpp"
#include "strix/weight/prefill_allocation.hpp"

namespace strix::qwen::prefill_lowbit {

inline std::optional<weight::PrefillAllocation> from_environment(bool eligible) {
    if (!eligible) return std::nullopt;
    const char* path = envcfg::text("STRIX_QWEN_PREFILL_LOWBIT_PLAN");
    if (path == nullptr || *path == '\0') return std::nullopt;
    return weight::PrefillAllocation::read_file(path);
}

[[nodiscard]] constexpr bool cuda_dense_rows(bool window, unsigned rows) {
    return !window && rows >= 64U;
}
[[nodiscard]] constexpr bool cuda_expert_rows(unsigned rows) {
    return rows >= 512U;
}

// These groups match the input segments and the split GDN/attention epilogues
// of the Flash prefill drivers. A routed bank is dispatched as a whole.
inline lowprec::PrefillProjectionSelection bind(const weight::PrefillAllocation& plan, unsigned l,
                                                std::optional<weight::PrefillAllocation::Width> dense_width = std::nullopt) {
    const auto group = [&](std::string_view role, std::initializer_list<std::string_view> names,
                           std::optional<weight::PrefillAllocation::Width> width) {
        return plan.admits_class(l, role, width) || plan.admits(l, names, width);
    };
    return {
        group("gdn_in", {"attn_qkv.weight", "attn_gate.weight"}, dense_width),
        group("gdn_out", {"ssm_out.weight"}, dense_width),
        group("attention_in", {"attn_q.weight", "attn_k.weight", "attn_v.weight"}, dense_width),
        group("attention_out", {"attn_output.weight"}, dense_width),
        group("shared_expert", {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}, dense_width),
        group("routed_experts", {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}, std::nullopt),
    };
}

}  // namespace strix::qwen::prefill_lowbit
