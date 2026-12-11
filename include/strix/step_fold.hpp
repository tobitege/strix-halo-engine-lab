#pragma once

#include "strix/env_flags.hpp"
#include "strix/execution_plan.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/launch_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::step_fold {

// One-row adjacent-step folds of the eager step loops (backend-neutral admission). Today one pair: an HC
// inject step and the HC mix step that consumes it (attn_inject -> mlp_hyper_mix, mlp_inject -> the next
// attn_hyper_mix or final_hyper_mix). The backend pair launcher may still decline (shape, storage, route);
// then both steps run as before. A fold never reorders arithmetic: the backend keeps the separate launches'
// expressions and operation order.
[[nodiscard]] constexpr bool inject_op(SerialOp op) noexcept {
    return op == SerialOp::attn_inject || op == SerialOp::mlp_inject;
}
[[nodiscard]] constexpr bool mix_op(SerialOp op) noexcept {
    return op == SerialOp::attn_hyper_mix || op == SerialOp::mlp_hyper_mix || op == SerialOp::final_hyper_mix;
}

// STRIX_HC_C1_INJECT_NORM=1: the one-row inject + HC mix pair (EXACT schedule; OFF until its device identity
// receipt). Off: the loops never ask the dispatcher for a pair.
[[nodiscard]] inline bool inject_mix_enabled() noexcept {
    static const bool on = ::strix::envcfg::flag("STRIX_HC_C1_INJECT_NORM", false);
    return on;
}

// True when steps[first] and steps[first + 1] form an admitted pair for rows logical rows. KernelStep(i) says
// whether step i is a kernel (not host/runtime) step.
template <class KernelStep>
[[nodiscard]] bool inject_mix_pair(std::span<const ExecutionStep> steps, std::size_t first, std::uint32_t rows,
    const KernelStep& kernel_step) {
    if (!inject_mix_enabled() || rows != 1U || first >= steps.size() || steps.size() - first < 2U) return false;
    const auto& inject = steps[first];
    const auto& mix = steps[first + 1U];
    const auto stateless = [](const ExecutionStep& s) {
        return s.reads_state == PersistentState::none && s.writes_state == PersistentState::none;
    };
    return inject_op(inject.op) && mix_op(mix.op) && stateless(inject) && stateless(mix) &&
        std::ranges::find(mix.dependencies, inject.id) != mix.dependencies.end() &&
        kernel_step(first) && kernel_step(first + 1U);
}

// Backend pair launchers, keyed by the two one-step launcher functions. A pair function returns false before
// enqueueing anything when its steps do not qualify. Registered once by the backend translation unit during
// static initialization.
using PairLaunchFunction = bool (*)(const ExecutionDispatchContext& first, void* first_user_data,
    const ExecutionDispatchContext& second, void* second_user_data);

struct PairLaunchEntry {
    ExecutionLaunchFunction first = nullptr;
    ExecutionLaunchFunction second = nullptr;
    PairLaunchFunction pair = nullptr;
};

inline std::array<PairLaunchEntry, 8>& pair_launch_table() {
    static std::array<PairLaunchEntry, 8> table{};
    return table;
}

inline bool register_pair_launch(ExecutionLaunchFunction first, ExecutionLaunchFunction second, PairLaunchFunction pair) {
    for (auto& entry : pair_launch_table()) {
        if (entry.first == first && entry.second == second) return entry.pair == pair;
        if (!entry.first) { entry = {first, second, pair}; return true; }
    }
    return false;
}

[[nodiscard]] inline PairLaunchFunction pair_launch_for(ExecutionLaunchFunction first, ExecutionLaunchFunction second) {
    if (!first || !second) return nullptr;
    for (const auto& entry : pair_launch_table())
        if (entry.first == first && entry.second == second) return entry.pair;
    return nullptr;
}

} // namespace strix::step_fold
