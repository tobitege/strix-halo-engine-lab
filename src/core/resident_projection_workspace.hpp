#pragma once

#include "strix/lowprec/tensor_projection.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::lowprec::resident_projection {

struct WorkspaceShape {
    std::size_t activations{}, partials{}, a8_codes{}, a8_scales{};

    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        return activations * sizeof(std::uint16_t) + (partials + a8_scales) * sizeof(float) + a8_codes;
    }

    // limit 0: the format's shared chunk (tensor_projection_chunk_rows); an image passes its own BF16 chunk.
    [[nodiscard]] constexpr unsigned chunk_rows(TensorActivation format, unsigned width,
                                                unsigned limit = 0U) const noexcept {
        if (width == 0U) return 0U;
        if (limit == 0U) limit = tensor_projection_chunk_rows(format);
        if (format == TensorActivation::bf16)
            return static_cast<unsigned>(std::min<std::size_t>(limit, activations / width));
        return static_cast<unsigned>(std::min({std::size_t{limit}, a8_codes / width, a8_scales}));
    }
};

// Capacity is also a dispatch input: it sets the number of rows prepared
// together. Loading a second projection role must leave that limit alone.
struct TargetWorkspaceShapes {
    WorkspaceShape head;
    WorkspaceShape attention;

    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        return head.bytes() + attention.bytes();
    }
};

} // namespace strix::lowprec::resident_projection
