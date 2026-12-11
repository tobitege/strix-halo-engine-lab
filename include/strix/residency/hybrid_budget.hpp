#pragma once

#include "strix/residency/expert_residency.hpp"

#include <cstdint>

namespace strix::residency {

// Fractions are measured against the target-only plan. A fully resident target
// always keeps every slot. A tiered target can set a stricter loss threshold.
struct HybridBudgetRule {
    std::uint64_t drop_draft_below_bytes = 0;
    std::uint32_t veto_slot_loss_permille = 0;  // 0 vetoes any loss
};

enum class DraftAdmission { admitted, small_budget, target_capacity, expert_residency };
DraftAdmission admit_draft(const HybridBudgetRule&, bool unified, const Decision& target,
                           const Decision& with_draft);
const char* draft_admission_name(DraftAdmission) noexcept;

// mtp_head is part of model.core. The adapter supplies the native KV,
// workspaces and history sizes for both session shapes.
Decision resolve_with_draft(const Options&, const ModelBytes&, const CardBytes&, const HostBytes&,
                            const SessionBytes& with_draft, const SessionBytes& target, const HybridBudgetRule&);

// Account for nonresident weights after the GPU/session plan. Host fixed bytes
// and the full pinned reservation must fit in RAM even when storage is available.
struct ColdBudget {
    std::uint64_t ram = 0, storage = 0;
    bool fits = false;
};

ColdBudget place_cold_weights(std::uint64_t bytes, HostBytes host, std::uint64_t fixed_host,
                              std::uint64_t pinned, bool unified);

}  // namespace strix::residency
