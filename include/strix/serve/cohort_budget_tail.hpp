#pragma once

#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>

namespace strix::serve {

// The lane's logical prefix can be shorter than its physical owner. Admit a
// target-only or uneven round as a unit so a pending row can share the verify
// pass with windows of different widths. The owner admission must prove serial
// equivalence for the real prefix and reserve space for all its physical rows.
template <class Fits>
[[nodiscard]] bool cohort_budget_tail_fits(std::span<const CohortGroup> groups, std::uint32_t max_owner_rows,
                                           std::uint32_t physical_budget, Fits fits) {
    if (groups.size() < 2U) return false;
    const auto first = groups.front().rows;
    if (first != 1U && std::ranges::all_of(groups, [first](const auto& group) { return group.rows == first; }))
        return false;

    for (const auto& group : groups) {
        if (group.rows == 0U || group.rows > max_owner_rows || group.prompt_window || group.reads_scores ||
            group.output != CohortOutput::greedy)
            return false;
        const auto owner = std::max(2U, std::bit_ceil(group.rows));
        if (owner > physical_budget || owner > max_owner_rows || !fits(group, owner)) return false;
        physical_budget -= owner;
    }
    return true;
}

} // namespace strix::serve
