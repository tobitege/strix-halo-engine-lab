#include "device.hpp"
#include "strix/spec/verify/target_rows.hpp"
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace strix::gemma4::dflash {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
}
CycleResult run_device_cycle(Target& target, KvTxn& transaction, DeviceDrafter& drafter,
    std::uint32_t anchor, std::uint32_t k, std::size_t budget, std::span<const std::uint32_t> eos,
    Acceptance* stats, DeviceTimings* timings, std::uint64_t stream, std::uint64_t generation) {
    CycleResult result;
    result.next_anchor = anchor;
    if (timings) *timings = {};
    if (!budget) return result;
    const auto position = transaction.frontier();
    if (drafter.frontier() != position)
        throw std::runtime_error("dflash: target/draft frontier mismatch");
    k = admit_window(k, position, budget, enabled_from_environment(), false);
    std::array<std::uint32_t, max_drafts> tokens{};
    if (k) {
        tokens = drafter.draft(anchor, position);
        if (timings) {
            timings->block_ms = drafter.timings().block_ms;
            timings->head_ms = drafter.timings().head_ms;
        }
    }
    const auto proposals = std::span<const std::uint32_t>(tokens).first(k);
    const auto plan = spec::target_rows<RowPlan>(transaction, position, anchor, proposals, stream, generation);
    auto start = Clock::now();
    const auto forward = target.forward_rows(plan);
    if (timings) timings->verify_ms = elapsed(start);
    if (forward.rows != plan.size() || !forward.vocab || forward.tap_width != drafter.shape().tap_width() ||
        forward.logits.size() != forward.rows * forward.vocab ||
        forward.taps.size() != forward.rows * forward.tap_width)
        throw std::runtime_error("dflash: invalid device target result");
    const auto greedy = spec::target_greedy_rows(
        forward.logits, plan.size(), forward.vocab, [](float value) {
        if (!std::isfinite(value)) throw std::runtime_error("dflash: nonfinite target logit");
    },
        [](float value, std::uint32_t id, float best, std::uint32_t chosen) {
            return gemma4::better(value, id, best, chosen);
        });
    Acceptance staged = stats ? *stats : Acceptance{};
    result.verdict = verify_greedy(proposals, greedy, budget, eos, &staged);
    spec::retain_target_taps(forward.taps, forward.tap_width, result.verdict.processed, position,
                             result.committed_taps, result.committed_positions);
    drafter.stage_append(result.committed_taps, result.committed_positions);
    if (timings) timings->append_ms = drafter.timings().append_ms;
    start = Clock::now();
    try {
        transaction.commit(result.verdict.processed);
        drafter.publish_append();
    } catch (...) { drafter.discard_append(); throw; }
    if (timings) timings->commit_ms = elapsed(start);
    if (stats) *stats = staged;
    result.next_anchor = result.verdict.emitted.back();
    return result;
}
} // namespace strix::gemma4::dflash
