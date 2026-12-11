#pragma once

#include "strix/engine_profile.hpp"

namespace strix::profile {

// A profile choice may fall back. An explicit setting that cannot be
// admitted must fail before the caller starts the fallback.
inline void decline_admission(Decline decline, const Entry* setting, std::ostream& out) {
    if (setting && (setting->status == Status::explicit_cli || setting->status == Status::explicit_env)) {
        require_recordable(decline);
        decline.effective.clear();
        throw std::invalid_argument(decline_line(decline));
    }
    record_decline(std::move(decline), out);
}

}  // namespace strix::profile
