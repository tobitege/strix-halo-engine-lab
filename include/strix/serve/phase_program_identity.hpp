#pragma once

#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::serve {

// Phase-program identity of one backend type (PhaseProgram): a co-forward step (verify_with_prompts) against the same
// programs called one by one (prefill_request per piece, the first id read right after its prefill, then verify), on
// two backends built in the same state. Equal first ids and verify picks mean the step keeps the solo bits of each
// pass; the caller then compares the committed state (commit both, decode on, compare). An engine's fixture runs it
// on its device backend; the host test runs it on a model backend.
struct PhaseIdentity {
    std::vector<std::uint32_t> solo_firsts, step_firsts, solo_top, step_top;
    [[nodiscard]] bool equal() const { return solo_firsts == step_firsts && solo_top == step_top; }
};

template <class Backend>
[[nodiscard]] PhaseIdentity phase_program_identity(Backend& solo, Backend& step, std::span<const CohortPrompt> prompts,
                                                   std::span<const CohortGroup> groups,
                                                   std::span<const std::uint32_t> tokens) {
    PhaseIdentity out;
    out.solo_top.assign(tokens.size(), 0U);
    out.step_top.assign(tokens.size(), 0U);
    const bool emits_first = solo.prefill_emits_first();
    for (const auto& m : prompts) {
        solo.prefill_request(m.lane, m.tokens, m.first,
                             CohortPrefillScope{m.prompt_rows != 0U ? m.prompt_rows : m.tokens.size(), m.positions, m.final});
        if (m.final && emits_first) out.solo_firsts.push_back(solo.prefill_top(m.lane));
    }
    if (!groups.empty()) solo.verify(groups, tokens, out.solo_top);
    step.verify_with_prompts(prompts, groups, tokens, out.step_top);
    for (const auto& m : prompts) {
        if (!m.final || !emits_first) continue;
        const auto* reply = static_cast<const CohortBackend&>(step).phase_reply(m.lane);
        out.step_firsts.push_back(reply ? reply->pick : step.prefill_top(m.lane));
    }
    return out;
}

}  // namespace strix::serve
