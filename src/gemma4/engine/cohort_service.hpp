#pragma once

#include "gemma4/engine/session_service.hpp"
#include "gemma4/engine/runtime.hpp"

namespace strix::gemma4::engine {

// Plain completions over the shared owner, for qualifying the packed
// target independently of chat continuation and drafter policy.
std::unique_ptr<strix::serve::SessionService> make_cohort_service(
    const ServePreparation&, SessionAssets, const std::string& prompt_u32);

} // namespace strix::gemma4::engine
