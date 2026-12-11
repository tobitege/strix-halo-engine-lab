#pragma once

#include "strix/session/slot_rows.hpp"

#include <span>

namespace strix::serve {

struct ResidentLowBitShape {
    unsigned live_lanes;
    unsigned physical_rows;

    [[nodiscard]] static constexpr ResidentLowBitShape mixed_pass(std::span<const session::SlotRows> lanes,
                                                                  unsigned rows, unsigned graph_width) noexcept {
        return {.live_lanes = static_cast<unsigned>(lanes.size()), .physical_rows = graph_width == 0U ? rows : graph_width};
    }
};

}  // namespace strix::serve
