#pragma once

#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/row_budget.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace strix::serve {

struct CohortWindowBudget {
    std::uint32_t rows;
    std::uint32_t lanes;
};

// Each lane needs an anchor and a segment. Preserve input order and use
// the same balanced partition for pricing, drafting and physical verification.
[[nodiscard]] constexpr CohortPasses cohort_window_passes(
    std::uint32_t lanes, CohortWindowBudget budget) noexcept {
    const auto cap = std::min(budget.rows, budget.lanes);
    return cap == 0U ? CohortPasses{} : plan_cohort_passes(lanes, cap);
}

struct CohortWindowPlacement {
    std::uint32_t index = 0;
    std::uint32_t rows = 0;
};

struct CohortWindow {
    std::vector<CohortWindowPlacement> entries;
    std::uint32_t rows = 0;
};

// Distribute rows above the anchors round-robin up to each lane's offered
// prefix. A zero offer denotes a plain lane. Each window is session-major.
[[nodiscard]] inline std::vector<CohortWindow> pack_cohort_windows(
    std::span<const std::uint32_t> offered, CohortWindowBudget budget) {
    const auto passes = cohort_window_passes(static_cast<std::uint32_t>(offered.size()), budget);
    std::vector<CohortWindow> windows;
    windows.reserve(passes.count);
    for (unsigned pass = 0; pass < passes.count; ++pass) {
        CohortWindow window;
        const auto first = passes.first(pass);
        window.rows = passes.rows(pass);
        window.entries.reserve(window.rows);
        for (auto lane = first; lane < first + window.rows; ++lane)
            window.entries.push_back({lane, 1U});
        for (bool grew = true; window.rows < budget.rows && grew;) {
            grew = false;
            for (auto& entry : window.entries) {
                if (window.rows == budget.rows) break;
                if (entry.rows >= offered[entry.index]) continue;
                ++entry.rows;
                ++window.rows;
                grew = true;
            }
        }
        windows.push_back(std::move(window));
    }
    return windows;
}

struct PricedCohortWindows {
    std::uint32_t budget = 0;
    std::uint32_t session_limit = 0;
    std::vector<std::uint32_t> rows;
};

// Offers are in preference order. Compare complete rounds using the shared
// row solver for each physical pass. The measured table in cost prices target
// verification and the planner includes separate draft work.
[[nodiscard]] PricedCohortWindows price_cohort_windows(
    std::span<const LaneDemand> lanes, std::span<const CohortWindowBudget> offers,
    const CycleCost& cost, double accept_prior, double switch_margin = 0.0);

}  // namespace strix::serve
