#pragma once

#include "strix/execution_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace strix::core::hc {

constexpr bool prefill_fold_rows(std::size_t rows) noexcept {
    return rows >= 16U && rows % 8U == 0U;
}

// For an admitted, unobserved fold, the rounded combine row can stay in the
// epilogue when its only consumer is the immediately following MLP injection.
inline bool prefill_combined_row_is_private(std::span<const ExecutionStep> steps, std::size_t first) {
    if (first >= steps.size() || steps.size() - first < 2U) return false;
    const auto& combine = steps[first];
    const auto& inject = steps[first + 1U];
    if (combine.op != SerialOp::moe_combine || inject.op != SerialOp::mlp_inject || combine.layer != inject.layer)
        return false;
    const auto consumes_combined = [&](const ExecutionStep& step) {
        return std::ranges::find(step.dependencies, combine.id) != step.dependencies.end();
    };
    return consumes_combined(inject) && std::ranges::none_of(steps.subspan(first + 2U), consumes_combined);
}

// Number of subsequent steps that the owner may take with this step. The caller's
// full-entry predicate excludes observed, skipped and differently sliced steps.
template <class FullEntry>
std::size_t prefill_fold_steps(std::span<const ExecutionStep> steps, std::size_t first,
    bool combine, bool inject, const FullEntry& full) {
    const auto stateless_full = [&](std::size_t i) {
        return i < steps.size() && steps[i].reads_state == PersistentState::none &&
            steps[i].writes_state == PersistentState::none && full(i);
    };
    const auto inject_step = [&](std::size_t i) {
        return stateless_full(i) && (steps[i].op == SerialOp::attn_inject || steps[i].op == SerialOp::mlp_inject);
    };
    const auto mix_step = [&](std::size_t i) {
        return stateless_full(i) && (steps[i].op == SerialOp::attn_hyper_mix ||
            steps[i].op == SerialOp::mlp_hyper_mix || steps[i].op == SerialOp::final_hyper_mix);
    };
    if (!stateless_full(first)) return 0U;
    if (combine && steps[first].op == SerialOp::moe_combine && inject_step(first + 1U) && mix_step(first + 2U))
        return 2U;
    if (inject && inject_step(first) && mix_step(first + 1U)) return 1U;
    return 0U;
}

}  // namespace strix::core::hc
