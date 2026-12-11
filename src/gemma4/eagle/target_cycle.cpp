#include "gemma4/eagle/eagle.hpp"
#include "spec/eagle/host_checks.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <chrono>
#include "strix/env_flags.hpp"

namespace strix::gemma4::eagle {

using host_detail::require;
using host_detail::finite_bits;
using host_detail::finite;
using host_detail::Clock;
using host_detail::elapsed;


namespace {
std::vector<std::uint32_t> greedy_rows(const ForwardResult& f, std::size_t rows) {
    std::vector<std::uint32_t> greedy(rows, 0);
    for (std::size_t r = 0; r < rows; ++r) {
        float best = -std::numeric_limits<float>::infinity();
        for (std::uint32_t id = 0; id < f.vocab; ++id) {
            const float x = f.logits[r * f.vocab + id];
            require(finite_bits(x), "nonfinite target logit");
            if (better(x, id, best, greedy[r])) { best = x; greedy[r] = id; }
        }
    }
    return greedy;
}
void check_forward(const ForwardResult& f, std::size_t rows, std::uint32_t hidden, bool want_hidden) {
    require(f.rows == rows && f.vocab > 0 && f.logits.size() == rows * f.vocab && f.tap_width == engine_taps * hidden &&
            f.taps.size() == rows * f.tap_width && (!want_hidden || f.hidden.size() == rows * hidden),
            "invalid target forward result");
    finite(f.taps, "target taps");
}
} // namespace

CycleResult run_cycle(Target& target, KvTxn& transaction, Drafter& drafter, std::uint32_t anchor, std::uint32_t k,
                      std::size_t budget, std::span<const std::uint32_t> eos, dflash::Acceptance* stats,
                      std::uint64_t stream, std::uint64_t generation) {
    CycleResult result;
    result.next_anchor = anchor;
    if (!budget) return result;
    const auto& c = drafter.config();
    const auto position = transaction.frontier();
    require(drafter.frontier() == position, "target/draft frontier mismatch");
    k = dflash::admit_window(std::min(k, max_depth), position, budget, enabled_from_environment(), false);
    if (position == 0) k = 0; // no committed row yet (one-token prompt): plain target step
    result.k = k;
    if (k) {
        const auto start = Clock::now();
        result.draft = drafter.draft(anchor, position, k);
        result.draft_ms = elapsed(start);
    }
    const bool hidden = c.needs_final();
    std::vector<RowPlan> plan(k + 1);
    for (std::uint32_t r = 0; r <= k; ++r)
        plan[r] = RowPlan{stream, generation, position + r, r ? result.draft.tokens[r - 1] : anchor, &transaction, r, true, hidden};
    auto start = Clock::now();
    const auto forward = target.forward_rows(plan);
    result.verify_ms = elapsed(start);
    check_forward(forward, plan.size(), c.hidden, hidden);
    const auto greedy = greedy_rows(forward, plan.size());
    dflash::Acceptance staged = stats ? *stats : dflash::Acceptance{};
    result.verdict = dflash::verify_greedy(std::span<const std::uint32_t>(result.draft.tokens).first(k), greedy, budget, eos, &staged);
    const auto processed = std::size_t(result.verdict.processed);
    std::vector<std::uint64_t> positions(processed);
    std::iota(positions.begin(), positions.end(), position);
    const Rows rows{std::span(forward.taps).first(processed * forward.tap_width),
                    hidden ? std::span(forward.hidden).first(processed * c.hidden) : std::span<const float>{},
                    std::span<const std::uint32_t>(result.verdict.emitted).first(processed), positions};
    start = Clock::now();
    drafter.stage(rows);
    result.stage_ms = elapsed(start);
    start = Clock::now();
    try {
        transaction.commit(processed);
        drafter.publish();
    } catch (...) { drafter.discard(); throw; }
    result.commit_ms = elapsed(start);
    if (stats) *stats = staged;
    result.next_anchor = result.verdict.emitted.back();
    return result;
}

std::uint32_t prefill(Target& target, const std::function<std::unique_ptr<KvTxn>()>& begin, Drafter& drafter,
                      std::span<const std::uint32_t> prompt, std::uint64_t stream, std::uint64_t generation) {
    require(!prompt.empty(), "empty prompt");
    const auto& c = drafter.config();
    const bool hidden = c.needs_final();
    std::size_t done = 0;
    const std::size_t n = prompt.size() - 1;
    while (done < n) {
        auto tx = begin();
        const auto position = tx->frontier();
        const auto rows = std::min<std::size_t>(max_rows, n - done);
        std::vector<RowPlan> plan(rows);
        std::vector<std::uint64_t> positions(rows);
        for (std::size_t r = 0; r < rows; ++r) {
            plan[r] = RowPlan{stream, generation, position + r, prompt[done + r], tx.get(), r, true, hidden};
            positions[r] = position + r;
        }
        const auto forward = target.forward_rows(plan);
        check_forward(forward, rows, c.hidden, hidden);
        drafter.stage({forward.taps, hidden ? std::span<const float>(forward.hidden) : std::span<const float>{},
                       prompt.subspan(done + 1, rows), positions});
        try {
            tx->commit(rows);
            drafter.publish();
        } catch (...) { drafter.discard(); throw; }
        done += rows;
    }
    return prompt.back();
}

}  // namespace strix::gemma4::eagle
