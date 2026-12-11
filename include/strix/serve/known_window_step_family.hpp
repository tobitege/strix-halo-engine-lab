#pragma once

// The step-family timer family (strix/serve/step_family_timer.hpp) of one known-window step mode. A cohort pass stamps
// a family boundary when consecutive steps change family (STRIX_STEP_FAMILY_TIMER), so the per-family receipt of a
// served round partitions the pass by operation class instead of charging it whole to `setup`.

#include "strix/serve/step_family_timer.hpp"
#include "strix/spec/verify/compiled_speculative_verify.hpp"

namespace strix::serve {

[[nodiscard]] constexpr StepFamily known_window_step_family(KnownWindowStepMode mode) noexcept {
    switch (mode) {
    case KnownWindowStepMode::r2_gdn_staged:
    case KnownWindowStepMode::gdn_rows:
    case KnownWindowStepMode::gdn_deferred_rows: return StepFamily::recurrent;
    case KnownWindowStepMode::r2_shared_q8:
    case KnownWindowStepMode::shared_rows: return StepFamily::shared_expert;
    case KnownWindowStepMode::routed_expert_union:
    case KnownWindowStepMode::moe_combine_rows: return StepFamily::moe_experts;
    case KnownWindowStepMode::moe_route_rows: return StepFamily::moe_route;
    case KnownWindowStepMode::hyper_mix_rows: return StepFamily::mixing;
    case KnownWindowStepMode::qsa_rows: return StepFamily::attn_core;  // the whole attention layer (projections included)
    case KnownWindowStepMode::inject_rows: return StepFamily::conv_residual;
    case KnownWindowStepMode::lm_head_rows: return StepFamily::head;
    case KnownWindowStepMode::r1_row_loop:
    case KnownWindowStepMode::ple_rows: return StepFamily::other;
    }
    return StepFamily::other;
}

}  // namespace strix::serve
