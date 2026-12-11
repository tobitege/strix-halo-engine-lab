#pragma once

#include "strix/head_argmax.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Target rows may supply a checked device winner or capped host logits in token-ID order.
// Strict comparison keeps the lowest ID on ties, including signed zero.
[[nodiscard]] inline std::uint32_t select_greedy_row(std::uint32_t vocab, std::span<const float> scores,
                                                    std::optional<std::uint32_t> device_pick = {}) {
    if (device_pick) {
        if (*device_pick >= vocab) throw std::invalid_argument("device winner outside vocabulary");
        return *device_pick;
    }
    if (scores.empty() || scores.size() != vocab) throw std::invalid_argument("invalid target score row");
    const auto pick = head_argmax::reference(scores);
    if (pick.nonfinite != 0U) throw std::invalid_argument("nonfinite target logits");
    return pick.index;
}

} // namespace strix::serve
