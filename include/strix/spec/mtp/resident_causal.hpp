#pragma once

#include "strix/spec/resident_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Causal predictors use the resident pass by default. Keep the same switch as
// block drafting so a process can force the same arm for both predictor types:
// the switch is tri-state here (unset = each predictor type's own default; "0" /
// "1" pin both), so it is read as a choice, not as a second default-on flag.
[[nodiscard]] inline bool causal_resident_runtime_enabled() {
    static const bool enabled = envcfg::choice("STRIX_SPEC_RESIDENT_RUNTIME", {"0", "1"}, 1) == 1;
    return enabled;
}

template <class Ticket, class TeacherRow>
[[nodiscard]] bool resident_first_cache_matches(const ResidentDraftCheckpoint<Ticket, TeacherRow>& checkpoint,
                                                const Ticket& source, std::uint32_t token) {
    return checkpoint.first_cache_reusable && checkpoint.anchor &&
        source.same_commit(*checkpoint.anchor) && source.source_position() == checkpoint.position &&
        source.view() == checkpoint.anchor->view() && token == checkpoint.pending;
}

// The verifier supplies committed teacher pairs. Rewind the tentative suffix,
// let the native backend replay the authoritative bytes, then retire the
// checkpoint only after the backend reaches the committed frontier.
template <class Ticket, class TeacherRow, class Invalidate, class Reuse, class Replay>
void reconcile_resident_causal_draft(ResidentDraftCheckpoint<Ticket, TeacherRow>& checkpoint,
    std::uint64_t& next, std::optional<Ticket>& previous, std::optional<std::uint32_t>& input,
    bool admit_first_cache, Invalidate invalidate, Reuse reuse, Replay replay) {
    if (!checkpoint.live() || !checkpoint.final_target)
        throw std::invalid_argument("causal draft reconciliation requires a committed frontier");
    checkpoint.rewind(next, previous, input, invalidate);
    const std::span<const TeacherRow> rows = checkpoint.replay;
    const bool reuse_first = admit_first_cache && !rows.empty() &&
        resident_first_cache_matches(checkpoint, rows.front().hidden, rows.front().next_input_token);
    if (reuse_first) reuse(rows.front());
    replay(rows.subspan(reuse_first ? 1U : 0U));
    if (next != checkpoint.final_target->source_position())
        throw std::invalid_argument("causal draft replay did not reach the committed frontier");
    checkpoint.finish();
}

template <class Row>
struct ResidentDraftStep {
    std::vector<bool> launched;
    std::vector<Row> batch;

    void reset(std::size_t lanes) {
        launched.assign(lanes, false);
        batch.clear();
    }
};

// Submit one depth across all live lanes before waiting on any lane. The
// native binding assembles the current physical rows in its admitted order.
template <class Row, class Submit, class Complete, class Finish>
void run_resident_draft_round_steps(std::vector<bool>& active, bool retain_scratch,
    Submit submit, Complete complete, Finish finish) {
    ResidentDraftStep<Row> resident;
    bool any;
    do {
        ResidentDraftStep<Row> transient;
        auto& step = retain_scratch ? resident : transient;
        step.reset(active.size());
        submit(active, step);
        any = false;
        for (std::size_t lane = 0; lane < active.size(); ++lane) {
            if (!active[lane]) continue;
            active[lane] = complete(lane, step.launched[lane]);
            any |= active[lane];
        }
        finish();
    } while (any);
}

}  // namespace strix::spec
