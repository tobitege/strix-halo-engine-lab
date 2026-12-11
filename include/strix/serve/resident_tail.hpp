#pragma once

#include "strix/env_flags.hpp"

namespace strix::serve {

// Capture and eager execution share the startup policy for resident overlap.
inline bool resident_tail_overlap_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_RESIDENT_TAIL_OVERLAP", true, EnvFlagMatch::exact);
    return enabled;
}

} // namespace strix::serve
