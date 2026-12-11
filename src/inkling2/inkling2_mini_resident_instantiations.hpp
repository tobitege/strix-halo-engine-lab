#pragma once

#include "inkling2_mini_resident_cohort.hpp"
#include "serve/resident_decoder_impl.hpp"
#include "serve/resident_forward_programs_impl.hpp"

namespace strix::serve {

template class ResidentForwardPrograms<inkling2::MiniForwardBackend>;
template class ResidentDecoder<inkling2::MiniResidentModel>;
template class FixedKvCohort<inkling2::MiniResidentDecoder>;
// STRIX_SPEC_LAGGED_COMMIT: the resident decoder takes the device lag (deferred reply, ring-seeded lagged round).
static_assert(FixedKvCohort<inkling2::MiniResidentDecoder>::device_lag_capable());

}  // namespace strix::serve
