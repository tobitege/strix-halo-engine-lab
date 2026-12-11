#include "strix/residency/hybrid_budget.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::residency {

DraftAdmission admit_draft(const HybridBudgetRule& rule, bool unified, const Decision& target,
                           const Decision& with_draft) {
    if (unified || !target.ok) return DraftAdmission::admitted;
    if (target.budget < rule.drop_draft_below_bytes) return DraftAdmission::small_budget;
    if (!with_draft.ok || with_draft.positions < target.positions)
        return DraftAdmission::target_capacity;
    if (with_draft.slots_per_layer >= target.slots_per_layer) return DraftAdmission::admitted;
    const auto loss = std::uint64_t{target.slots_per_layer} - with_draft.slots_per_layer;
    if (target.mode == Mode::full || 1000U * loss >=
        std::uint64_t{target.slots_per_layer} * rule.veto_slot_loss_permille)
        return DraftAdmission::expert_residency;
    return DraftAdmission::admitted;
}

const char* draft_admission_name(DraftAdmission value) noexcept {
    switch (value) {
    case DraftAdmission::admitted: return "admitted";
    case DraftAdmission::small_budget: return "small-budget";
    case DraftAdmission::target_capacity: return "target-capacity";
    case DraftAdmission::expert_residency: return "expert-residency";
    }
    return "unknown";
}

Decision resolve_with_draft(const Options& options, const ModelBytes& model, const CardBytes& card,
                            const HostBytes& host, const SessionBytes& with_draft, const SessionBytes& target,
                            const HybridBudgetRule& rule) {
    auto drafted = resolve(options, model, card, with_draft, host);
    if (!options.protect_draft_residency || options.unified_memory || model.mtp_head == 0) return drafted;
    if (model.mtp_head > model.core) throw std::invalid_argument("residency: drafter bytes exceed model core");
    auto plain_model = model;
    plain_model.core -= plain_model.mtp_head;
    plain_model.mtp_head = 0;
    auto plain = resolve(options, plain_model, card, target, host);
    const auto admission = admit_draft(rule, options.unified_memory, plain, drafted);
    if (admission == DraftAdmission::admitted) return drafted;
    plain.draft_veto = draft_admission_name(admission);
    return plain;
}

ColdBudget place_cold_weights(std::uint64_t bytes, HostBytes host, std::uint64_t fixed_host,
                              std::uint64_t pinned, bool unified) {
    if (unified) return {0, 0, bytes == 0};
    if (fixed_host > host.available || pinned > host.available - fixed_host) return {};
    const auto ram = std::min(bytes, host.available - fixed_host - pinned);
    const auto storage = bytes - ram;
    return {ram, storage, storage <= host.cold_storage};
}

}  // namespace strix::residency
