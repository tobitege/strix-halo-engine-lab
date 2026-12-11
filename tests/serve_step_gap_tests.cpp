// StepGapLedger (strix/serve/step_gap.hpp): the time between two decode steps is split into busy gaps (draft, prefill,
// host residual) and idle gaps (no running request, or longer than the idle limit), so a loop receipt never divides idle
// time or deliberate between-step work by its step count.
#include "strix/serve/step_gap.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

using Ledger = strix::serve::StepGapLedger;
using Clock = Ledger::Clock;

Clock::time_point at_ms(int ms) { return Clock::time_point{} + std::chrono::milliseconds(ms); }

}  // namespace

int main() {
    {  // back-to-back steps of one running request: every gap is busy host time
        Ledger g;
        g.step_begin(at_ms(1000));  // the first step has no gap
        g.step_end(at_ms(1040));
        g.step_begin(at_ms(1041));
        g.step_end(at_ms(1081));
        g.step_begin(at_ms(1083));
        g.step_end(at_ms(1123));
        const auto& t = g.totals();
        check(t.steps == 3U && t.busy_gaps == 2U && t.idle_gaps == 0U, "two busy gaps over three steps");
        check(near(t.busy_s, 0.003) && near(t.host_s(), 0.003), "busy gaps are host residual without recorded work");
        check(near(Ledger::Totals::per(t.busy_s, t.busy_gaps), 1.5), "1.5 ms per busy gap");
    }
    {  // the request finished (no running request): the gap up to the next request's first step is idle, not per step
        Ledger g;
        g.step_begin(at_ms(0));
        g.step_end(at_ms(16));
        g.mark_idle();               // running set empty after this step
        g.step_begin(at_ms(5016));   // next request 5 s later (client turnaround + prefill)
        g.step_end(at_ms(5032));
        g.step_begin(at_ms(5032));
        g.step_end(at_ms(5048));
        const auto& t = g.totals();
        check(t.idle_gaps == 1U && near(t.idle_s, 5.0), "the 5 s gap is idle");
        check(t.busy_gaps == 1U && near(t.busy_s, 0.0), "only the back-to-back gap is busy");
    }
    {  // the last request finished inside a step: the gap that step opens is idle
        Ledger g;
        g.step_begin(at_ms(0));
        g.mark_idle();
        g.step_end(at_ms(16));
        g.step_begin(at_ms(300));
        g.step_end(at_ms(316));
        check(g.totals().idle_gaps == 1U && g.totals().busy_gaps == 0U, "idle marked during a step applies to its gap");
    }
    {  // a gap at or above the idle limit is idle even with requests running
        Ledger g(1.0);
        g.step_begin(at_ms(0));
        g.step_end(at_ms(10));
        g.step_begin(at_ms(1010));
        check(g.totals().idle_gaps == 1U && g.totals().busy_gaps == 0U, "1 s gap is idle");
    }
    {  // drafting and prefill inside a busy gap are attributed; the rest is host
        Ledger g;
        g.step_begin(at_ms(0));
        g.step_end(at_ms(50));
        g.add(Ledger::Work::draft, at_ms(50), at_ms(60));    // 10 ms DSpark draft
        g.add(Ledger::Work::prefill, at_ms(60), at_ms(90));  // 30 ms admission prefill
        g.step_begin(at_ms(91));
        g.step_end(at_ms(141));
        const auto& t = g.totals();
        check(t.busy_gaps == 1U && near(t.busy_s, 0.041), "41 ms busy gap");
        check(near(t.draft_s, 0.010) && near(t.prefill_s, 0.030), "draft 10 ms, prefill 30 ms");
        check(near(t.host_s(), 0.001), "1 ms host residual");
    }
    {  // work that started before the gap (a prefill running a lead step) only counts its part inside the gap
        Ledger g;
        g.step_begin(at_ms(0));
        g.step_end(at_ms(50));
        g.add(Ledger::Work::prefill, at_ms(20), at_ms(70));  // began inside the step
        g.step_begin(at_ms(70));
        const auto& t = g.totals();
        check(near(t.prefill_s, 0.020) && near(t.host_s(), 0.0), "prefill clamped to the open gap");
        g.add(Ledger::Work::draft, at_ms(70), at_ms(80));  // no gap open: ignored
        g.step_end(at_ms(100));
        g.step_begin(at_ms(100));
        check(near(g.totals().draft_s, 0.0), "work outside a gap is not counted");
    }
    {  // recorded work never makes the residual negative or exceeds the gap
        Ledger g;
        g.step_begin(at_ms(0));
        g.step_end(at_ms(10));
        g.add(Ledger::Work::draft, at_ms(10), at_ms(14));
        g.add(Ledger::Work::draft, at_ms(10), at_ms(14));  // overlapping records
        g.step_begin(at_ms(15));
        const auto& t = g.totals();
        check(near(t.draft_s, 0.005) && near(t.host_s(), 0.0), "draft capped at the gap");
    }
    if (failures == 0) std::printf("serve_step_gap_tests: PASS\n");
    return failures == 0 ? 0 : 1;
}
