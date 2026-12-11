#pragma once

#include "bf16_projection_batch.hpp"

namespace strix::core {

// The prepared weight table is scoped to the checkpoint and resolved
// projection policy. Match both the source identity and the logical shape.
template <class Image>
struct PreparedBf16Projection {
    const std::uint16_t* source{};
    unsigned outputs{}, inputs{};
    Image image{};

    [[nodiscard]] constexpr bool matches(const Bf16RowProjection& projection, unsigned width) const {
        return projection.weights && source == projection.weights && outputs == projection.outputs &&
               inputs == width && projection.contiguous(width) && !projection.round_bf16;
    }
};

}  // namespace strix::core
