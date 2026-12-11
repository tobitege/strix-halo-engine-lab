#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

// Host time between two consecutive decode steps of one serve loop, split by cause. A loop that divides every gap by
// its step count reports the time with no running request (startup, client turnaround, the next request's prompt) and
// the work it runs between steps on purpose (drafting, prompt prefill) as per-step host overhead. The ledger keeps:
//   idle    gaps during which the loop had no running request (mark_idle), or longer than the idle limit;
//   busy    the other gaps, with the draft and prefill work recorded inside them and the host residual (the rest).
// Work is clamped to the open gap, so a prefill that itself runs a step only counts its part after that step.
namespace strix::serve {

class StepGapLedger {
public:
    using Clock = std::chrono::steady_clock;
    enum class Work : unsigned { draft = 0U, prefill = 1U };

    struct Totals {
        std::uint64_t steps = 0, busy_gaps = 0, idle_gaps = 0;
        double busy_s = 0.0, idle_s = 0.0, draft_s = 0.0, prefill_s = 0.0;
        // busy gap time not explained by recorded draft / prefill work: the loop's own host cost between steps
        [[nodiscard]] double host_s() const { return std::max(0.0, busy_s - draft_s - prefill_s); }
        [[nodiscard]] static double per(double seconds, std::uint64_t n) {
            return n != 0U ? 1e3 * seconds / static_cast<double>(n) : 0.0;
        }
    };

    explicit StepGapLedger(double idle_limit_s = 1.0) : idle_limit_s_(idle_limit_s) {}

    // A step starts: the gap since the previous step's end is classified. The first step has no gap.
    void step_begin(Clock::time_point t) {
        if (open_) {
            const double gap = seconds(t - gap_start_);
            if (idle_ || gap >= idle_limit_s_) {
                ++totals_.idle_gaps;
                totals_.idle_s += gap;
            } else {
                ++totals_.busy_gaps;
                totals_.busy_s += gap;
                totals_.draft_s += std::min(gap, work_[0]);
                totals_.prefill_s += std::min(std::max(0.0, gap - work_[0]), work_[1]);
            }
        }
        open_ = false;
    }
    // A step ends: a new gap opens.
    void step_end(Clock::time_point t) {
        ++totals_.steps;
        open_ = true;
        idle_ = idle_pending_;  // the last request finished inside this step
        idle_pending_ = false;
        gap_start_ = t;
        work_[0] = work_[1] = 0.0;
    }
    // The loop has no running request now: the open gap (or the next one) is idle time.
    void mark_idle() { (open_ ? idle_ : idle_pending_) = true; }
    // Work of one kind ran over [start, end) between steps; only its part inside the open gap counts.
    void add(Work w, Clock::time_point start, Clock::time_point end) {
        if (!open_) return;
        const auto from = std::max(start, gap_start_);
        if (end > from) work_[static_cast<unsigned>(w)] += seconds(end - from);
    }

    [[nodiscard]] const Totals& totals() const { return totals_; }

private:
    static double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

    double idle_limit_s_;
    Totals totals_{};
    Clock::time_point gap_start_{};
    double work_[2] = {0.0, 0.0};
    bool open_ = false, idle_ = false, idle_pending_ = false;
};

}  // namespace strix::serve
