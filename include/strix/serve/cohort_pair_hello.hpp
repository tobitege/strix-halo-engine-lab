#pragma once

#include "strix/pair/handshake.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/row_budget.hpp"

namespace strix::serve {

[[nodiscard]] constexpr unsigned pair_step_rows(bool wide, unsigned base_rows, unsigned slots,
                                                unsigned rows_per_slot, unsigned capacity,
                                                CohortStepLimits step = {}) noexcept {
    return wide ? cohort_target_rows(step, std::min(capacity, exec::kCohortTableMaxRows), base_rows, slots, rows_per_slot)
                : base_rows;
}

// Native cohort bindings reserve the last strict contract word for the
// effective target width. Both peers validate it in the existing hello.
inline constexpr std::string_view kPairStepRowsField = "target step rows";

inline void bind_pair_step_rows(pair::PairHello& hello, std::uint32_t rows) noexcept {
    hello.contract.back() = rows;
}

}  // namespace strix::serve
