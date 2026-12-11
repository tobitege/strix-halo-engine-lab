#pragma once

#include "inkling2_mini_resident_model.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

namespace strix::serve {
extern template class FixedKvCohort<inkling2::MiniResidentDecoder>;
}  // namespace strix::serve
