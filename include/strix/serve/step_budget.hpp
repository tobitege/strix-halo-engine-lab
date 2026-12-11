#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/cohort_host_timing.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
namespace strix::serve {

// STRIX_SERVE_STEP_BUDGET=N: one aggregated step-budget line every N cohort steps (0 = off, the default).
// Read once; off costs one cached test per turn and one null thread-local load per stage mark.
inline std::uint32_t step_budget_steps() {
    static const std::uint32_t steps = envcfg::number<std::uint32_t>("STRIX_SERVE_STEP_BUDGET", 0U, 0U, 1000000U);
    return steps;
}

// STRIX_SERVE_STEP_BUDGET_GRAPH=1 (exact, default off; only with STRIX_SERVE_STEP_BUDGET): the stage marks issued while
// a step graph is captured become timing event-record nodes of that graph (CUDA; HIP keeps skipping them), so the
// budget line also splits the replayed device time by stage (dev.g.*). Event nodes carry no arithmetic: the ids are
// unchanged; the ~250 extra nodes of a marked step cost device time, so compare it with an unmarked run.
inline bool step_budget_graph_marks() {
    static const bool on = step_budget_steps() != 0U &&
                           envcfg::flag("STRIX_SERVE_STEP_BUDGET_GRAPH", false, EnvFlagMatch::exact);
    return on;
}

// Device stages of one cohort step. The interval from a mark to the next mark is charged to the first mark's stage.
// idle: the host waits on a device reply (from the end of the work before the wait to the next submit).
// between: from a step's last mark to the next step's first mark (device time not covered by any step).
enum class StepStage : unsigned { other, controller, attention, convolution, moe, head, graph, idle, between, count };

inline constexpr std::array<const char*, static_cast<std::size_t>(StepStage::count)> step_stage_names{
    "other", "controller", "attention", "convolution", "moe", "head", "graph", "idle", "between"};

struct StepBudgetDevice {
    std::array<double, static_cast<std::size_t>(StepStage::count)> ms{};
    std::uint64_t steps = 0, marks = 0, skipped_capture = 0, dropped_steps = 0, overflow = 0;
    std::int64_t mark_host_ns = 0;  // host time spent recording marks (the clock's own cost)
    // Replays of marked graphs (STRIX_SERVE_STEP_BUDGET_GRAPH): ms by stage inside the graph (`graph` = launch to the
    // first in-graph mark), resolved replays, replays overwritten by a later replay of the same graph before they were
    // read, and in-graph marks that could not be captured (pool empty, overflow, backend without external records).
    std::array<double, static_cast<std::size_t>(StepStage::count)> graph_ms{};
    std::uint64_t graph_replays = 0, graph_overwritten = 0, graph_unmarked = 0;
};

// Charges one resolved replay of a marked graph. `stages` are the in-graph marks in capture order; `gaps` has
// stages.size() + 1 entries: [0] the launch mark to the first in-graph mark, [i] (1 <= i < n) mark i-1 to mark i, [n]
// the last in-graph mark to the mark after the launch. A negative gap (unavailable) is not charged. The interval from
// a mark to the next is charged to the first mark's stage, as outside graphs.
inline void charge_graph_replay(StepBudgetDevice& device, std::span<const StepStage> stages,
                                std::span<const float> gaps) noexcept {
    if (stages.empty() || gaps.size() != stages.size() + 1U) return;
    const auto charge = [&](StepStage stage, float ms) {
        if (ms >= 0.0F) device.graph_ms[static_cast<std::size_t>(stage)] += static_cast<double>(ms);
    };
    charge(StepStage::graph, gaps[0]);
    for (std::size_t i = 1; i < stages.size(); ++i) charge(stages[i - 1U], gaps[i]);
    charge(stages.back(), gaps[stages.size()]);
    ++device.graph_replays;
}
// Host intervals (ns sums) of the steps of one bucket.
struct StepBudgetBucket {
    enum Part : unsigned {
        inter_turn, session_admit, admission, proposal, plan, submit_lead, verify_host, wait, decision, commit,
        output, finish, turn, parts
    };
    static constexpr std::array<const char*, parts> names{
        "inter_turn", "session_admit", "admission", "proposal", "plan", "submit_lead", "verify_host", "wait",
        "decision", "commit", "output", "finish", "turn"};
    std::array<std::int64_t, parts> ns{};
    std::int64_t turn_max_ns = 0;
    std::uint64_t steps = 0, rows = 0, lanes = 0, prompt_rows = 0, passes = 0, replays = 0, captures = 0, waits = 0;
};

// Owner-thread aggregate. The active budget is thread-local: only the synchronous issuer of a cohort step records.
class StepBudget {
public:
    // Stage clock hooks (installed by the device clock of this thread; null without one).
    struct DeviceHooks {
        void* context = nullptr;
        void (*mark_idle)(void*) = nullptr;   // the host starts waiting on a device reply
        void (*end_step)(void*) = nullptr;    // the step's last mark
    };

    explicit StepBudget(std::uint32_t every) noexcept : every_(every == 0U ? 1U : every) {}

    static StepBudget* active() noexcept { return active_; }
    std::uint64_t step_id() const noexcept { return step_id_; }
    StepBudgetDevice& device() noexcept { return device_; }
    DeviceHooks& hooks() noexcept { return hooks_; }

    class Scope {
    public:
        explicit Scope(StepBudget* budget) noexcept
            : previous_(active_), previous_mark_(StepWaitHook::mark), previous_context_(StepWaitHook::context) {
            active_ = budget;
            if (!budget) return;
            ++budget->step_id_;
            StepWaitHook::mark = &StepBudget::note_wait;
            StepWaitHook::context = budget;
        }
        ~Scope() {
            active_ = previous_;
            StepWaitHook::mark = previous_mark_;
            StepWaitHook::context = previous_context_;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        StepBudget* previous_;
        void (*previous_mark_)(void*);
        void* previous_context_;
    };

    static void note_wait(void* context) noexcept {
        const auto* budget = static_cast<const StepBudget*>(context);
        if (budget && budget->hooks_.mark_idle) budget->hooks_.mark_idle(budget->hooks_.context);
    }
    void end_step() noexcept {
        if (hooks_.end_step) hooks_.end_step(hooks_.context);
    }

    // Adds one finished turn; inter_turn runs from the previous recorded turn's end (an idle turn restarts it).
    void add(const CohortHostStep& s) {
        auto& b = buckets_[s.prompt_rows != 0U ? 1U : 0U];
        const auto span = [&](StepBudgetBucket::Part part, std::int64_t from, std::int64_t to) {
            if (from != 0 && to >= from) b.ns[part] += to - from;
        };
        span(StepBudgetBucket::inter_turn, last_turn_end_, s.turn_start);
        span(StepBudgetBucket::session_admit, s.turn_start, s.step_start);
        span(StepBudgetBucket::admission, s.step_start, s.admission_end);
        span(StepBudgetBucket::proposal, s.proposal_start, s.proposal_end);
        span(StepBudgetBucket::plan, s.proposal_end, s.plan_end);
        span(StepBudgetBucket::submit_lead, s.verify_start, s.first_submit);
        span(StepBudgetBucket::verify_host, s.first_submit != 0 ? s.first_submit : s.verify_start, s.verify_end);
        b.ns[StepBudgetBucket::wait] += s.readback_ns;
        span(StepBudgetBucket::decision, s.verify_end, s.decision_end);
        span(StepBudgetBucket::commit, s.decision_end, s.commit_end);
        span(StepBudgetBucket::output, s.output_start, s.output_end);
        span(StepBudgetBucket::finish, s.step_end, s.turn_end);
        span(StepBudgetBucket::turn, s.turn_start, s.turn_end);
        if (s.turn_start != 0 && s.turn_end > s.turn_start && s.turn_end - s.turn_start > b.turn_max_ns)
            b.turn_max_ns = s.turn_end - s.turn_start;
        if (s.turn_end != 0) last_turn_end_ = s.turn_end;
        ++b.steps;
        b.rows += s.rows;
        b.lanes += s.lanes;
        b.prompt_rows += s.prompt_rows;
        b.passes += s.passes;
        b.replays += s.replays;
        b.captures += s.captures;
        b.waits += s.waits;
        if (++pending_ >= every_) flush();
    }

    // A turn without a step: the owner loop gap restarts at its end.
    void idle_turn() noexcept { last_turn_end_ = 0; }

    [[nodiscard]] std::string line() const {
        std::string out = "strix-step-budget/v1 window=" + std::to_string(window_);
        const auto us = [](std::int64_t ns, std::uint64_t n) { return n == 0U ? 0.0 : static_cast<double>(ns) / 1000.0 / static_cast<double>(n); };
        char buf[384];
        for (unsigned k = 0; k < 2U; ++k) {
            const auto& b = buckets_[k];
            const char* tag = k == 0U ? "decode" : "prompt";
            std::snprintf(buf, sizeof buf, " %s.steps=%llu %s.rows=%.1f %s.lanes=%.1f", tag,
                static_cast<unsigned long long>(b.steps), tag, b.steps ? static_cast<double>(b.rows) / static_cast<double>(b.steps) : 0.0,
                tag, b.steps ? static_cast<double>(b.lanes) / static_cast<double>(b.steps) : 0.0);
            out += buf;
            for (unsigned p = 0; p < StepBudgetBucket::parts; ++p) {
                std::snprintf(buf, sizeof buf, " %s.%s_us=%.1f", tag, StepBudgetBucket::names[p], us(b.ns[p], b.steps));
                out += buf;
            }
            std::snprintf(buf, sizeof buf, " %s.turn_max_us=%.1f %s.passes=%llu %s.replays=%llu %s.captures=%llu %s.waits=%llu",
                tag, static_cast<double>(b.turn_max_ns) / 1000.0, tag, static_cast<unsigned long long>(b.passes), tag,
                static_cast<unsigned long long>(b.replays), tag, static_cast<unsigned long long>(b.captures), tag,
                static_cast<unsigned long long>(b.waits));
            out += buf;
        }
        const auto& d = device_;
        std::snprintf(buf, sizeof buf, " dev.steps=%llu", static_cast<unsigned long long>(d.steps));
        out += buf;
        for (std::size_t s = 0; s < d.ms.size(); ++s) {
            std::snprintf(buf, sizeof buf, " dev.%s_us=%.1f", step_stage_names[s],
                d.steps ? d.ms[s] * 1000.0 / static_cast<double>(d.steps) : 0.0);
            out += buf;
        }
        std::snprintf(buf, sizeof buf, " dev.marks=%llu dev.mark_host_us=%.1f dev.skipped_capture=%llu dev.dropped_steps=%llu dev.overflow=%llu",
            static_cast<unsigned long long>(d.marks), d.steps ? static_cast<double>(d.mark_host_ns) / 1000.0 / static_cast<double>(d.steps) : 0.0,
            static_cast<unsigned long long>(d.skipped_capture), static_cast<unsigned long long>(d.dropped_steps),
            static_cast<unsigned long long>(d.overflow));
        out += buf;
        if (d.graph_replays != 0U || d.graph_overwritten != 0U || d.graph_unmarked != 0U) {
            for (std::size_t s = 0; s < d.graph_ms.size(); ++s) {
                std::snprintf(buf, sizeof buf, " dev.g.%s_us=%.1f", step_stage_names[s],
                    d.steps ? d.graph_ms[s] * 1000.0 / static_cast<double>(d.steps) : 0.0);
                out += buf;
            }
            std::snprintf(buf, sizeof buf, " dev.g.replays=%llu dev.g.overwritten=%llu dev.g.unmarked=%llu",
                static_cast<unsigned long long>(d.graph_replays), static_cast<unsigned long long>(d.graph_overwritten),
                static_cast<unsigned long long>(d.graph_unmarked));
            out += buf;
        }
        return out;
    }

    void flush() {
        if (pending_ == 0U) return;
        const auto text = line();
        std::fprintf(stderr, "%s\n", text.c_str());
        ++window_;
        pending_ = 0;
        buckets_ = {};
        device_ = {};
    }

    [[nodiscard]] const StepBudgetBucket& bucket(bool prompt) const noexcept { return buckets_[prompt ? 1U : 0U]; }

private:
    static inline thread_local StepBudget* active_ = nullptr;
    std::uint32_t every_;
    std::uint32_t pending_ = 0;
    std::uint64_t window_ = 0, step_id_ = 0;
    std::int64_t last_turn_end_ = 0;
    std::array<StepBudgetBucket, 2> buckets_{};
    StepBudgetDevice device_{};
    DeviceHooks hooks_{};
};

}  // namespace strix::serve
