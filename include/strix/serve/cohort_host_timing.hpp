#pragma once

#include "strix/env_flags.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace strix::serve {

inline bool host_pipeline_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_HOST_PIPELINE", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool host_step_timing_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_HOST_TIMING", false, EnvFlagMatch::exact);
    return enabled;
}

struct CohortHostStep {
    static std::int64_t now() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    std::int64_t turn_start = 0, step_start = 0, admission_end = 0;
    std::int64_t proposal_start = 0, proposal_end = 0, plan_end = 0;
    std::int64_t verify_start = 0, first_submit = 0, verify_end = 0;
    std::int64_t decision_end = 0, commit_end = 0, output_start = 0, output_end = 0;
    std::int64_t step_end = 0, turn_end = 0, readback_ns = 0;
    std::uint64_t step = 0, prompt_rows = 0, h2d_bytes = 0, d2h_bytes = 0;
    std::size_t lanes = 0, rows = 0, score_lanes = 0, draft_jobs = 0, reused = 0;
    std::size_t published = 0, output_calls = 0, admitted = 0, native_lanes = 0;
    unsigned passes = 0, replays = 0, captures = 0, waits = 0, mailbox_waits = 0, finished = 0;
    unsigned spec_rounds = 0, spec_fence_waits = 0;  // speculative rounds read, and those that blocked on their fence
    bool prepared = false, advance_allowed = false;
};

// The step-budget clock of this thread (strix/serve/step_stage_clock.hpp) is told when the host starts waiting on a
// device reply, so the device time until the next submit reads as idle. Null unless STRIX_SERVE_STEP_BUDGET is set.
struct StepWaitHook {
    static inline thread_local void (*mark)(void*) = nullptr;
    static inline thread_local void* context = nullptr;
};

// Only the synchronous issuer of a cohort step records its device waits.
class CohortHostTimingScope {
public:
    explicit CohortHostTimingScope(CohortHostStep* step) noexcept : previous_(std::exchange(active_, step)) {}
    ~CohortHostTimingScope() { active_ = previous_; }
    CohortHostTimingScope(const CohortHostTimingScope&) = delete;
    CohortHostTimingScope& operator=(const CohortHostTimingScope&) = delete;

    class ReplyWait {
    public:
        explicit ReplyWait(bool mailbox = false) noexcept
            : step_(active_), begin_(step_ ? CohortHostStep::now() : 0), mailbox_(mailbox) {
            if (StepWaitHook::mark) StepWaitHook::mark(StepWaitHook::context);
        }
        ~ReplyWait() {
            if (!step_) return;
            step_->readback_ns += CohortHostStep::now() - begin_;
            ++step_->waits;
            if (mailbox_) ++step_->mailbox_waits;
        }
        ReplyWait(const ReplyWait&) = delete;
        ReplyWait& operator=(const ReplyWait&) = delete;

    private:
        CohortHostStep* step_;
        std::int64_t begin_;
        bool mailbox_;
    };

    // One speculative round reply was read; `blocked` when the host waited on its fence (receipt
    // spec_fence_waits_per_round).
    static void note_spec_round(bool blocked) noexcept {
        if (!active_) return;
        ++active_->spec_rounds;
        if (blocked) ++active_->spec_fence_waits;
    }

private:
    static inline thread_local CohortHostStep* active_ = nullptr;
    CohortHostStep* previous_;
};

}  // namespace strix::serve
