#pragma once

#include "strix/known_window_cohort.hpp"

namespace strix::serve {

// Shared by the HIP launchers reached from the tiled CLI and the HTTP cohort.
[[nodiscard]] inline bool cohort_exact_weight_reuse(std::string_view family) {
    static const bool enabled = envcfg::flag("STRIX_COHORT_EXACT_WEIGHT_REUSE", true);
    return enabled && !known_window_cohort_feature_off(family);
}

} // namespace strix::serve
