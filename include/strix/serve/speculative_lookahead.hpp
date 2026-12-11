#pragma once

#include "strix/env_flags.hpp"

namespace strix::serve {

[[nodiscard]] inline bool speculative_graph_lookahead_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_LOOKAHEAD", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve
