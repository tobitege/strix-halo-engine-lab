#include "gemma4/dflash/dflash.hpp"
#include "strix/spec/verify/target_rows.hpp"
#include "spec/dflash/host_checks.hpp"
#include <algorithm>
#include <chrono>
#include "strix/env_flags.hpp"

namespace strix::gemma4::dflash {

using host_detail::require;
using host_detail::finite;

bool enabled_from_environment() {
    const char* value = strix::envcfg::lookup_unrecorded("STRIX_G4_DFLASH");
    return !value || std::string(value) != "0";
}

CycleResult run_cycle(Target& target, KvTxn& transaction, std::uint32_t anchor, std::uint32_t k,
    const DraftCallback& draft, std::size_t budget, std::span<const std::uint32_t> eos, Acceptance* stats,
    std::uint64_t stream, std::uint64_t generation) {
    CycleResult result;
    result.next_anchor = anchor;
    if (budget == 0) return result;
    const std::uint64_t position = transaction.frontier();
    k = admit_window(k, position, budget, enabled_from_environment(), false);
    std::array<std::uint32_t, max_drafts> tokens{};
    if (k > 0) { require(static_cast<bool>(draft), "missing draft callback"); tokens = draft(); }
    const auto proposals = std::span<const std::uint32_t>(tokens).first(k);
    const auto plan = spec::target_rows<RowPlan>(transaction, position, anchor, proposals, stream, generation);
    const ForwardResult forward = target.forward_rows(plan);
    require(forward.rows == plan.size() && forward.vocab > 0 &&
            forward.logits.size() == forward.rows * forward.vocab &&
            forward.taps.size() == forward.rows * forward.tap_width, "invalid target forward result");
    finite(forward.logits); finite(forward.taps);
    const auto greedy = spec::target_greedy_rows(
        forward.logits, plan.size(), forward.vocab, [](float) {},
        [](float value, std::uint32_t id, float best, std::uint32_t chosen) {
            return gemma4::better(value, id, best, chosen);
        });
    result.verdict = verify_greedy(proposals, greedy, budget, eos, stats);
    spec::retain_target_taps(forward.taps, forward.tap_width, result.verdict.processed, position,
                             result.committed_taps, result.committed_positions);
    result.next_anchor = result.verdict.emitted.back();
    transaction.commit(result.verdict.processed);
    return result;
}

}  // namespace strix::gemma4::dflash
