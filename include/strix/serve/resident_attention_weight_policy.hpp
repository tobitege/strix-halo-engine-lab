#pragma once

#include "strix/lowprec/tensor_projection.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <string_view>

namespace strix::serve {

struct ResidentAttentionWeightPolicy {
    bool tensor_bound{};
    bool cuda_e4m3{};

    [[nodiscard]] constexpr bool retain_bf16() const noexcept {
        return tensor_bound && cuda_e4m3;
    }

    [[nodiscard]] constexpr bool replaces_bf16() const noexcept {
        return tensor_bound && !cuda_e4m3;
    }

    [[nodiscard]] constexpr bool use_tensor(ResidentAppendKind kind, unsigned live_rows) const noexcept {
        return tensor_bound && live_rows != 0U && (!cuda_e4m3 || kind != ResidentAppendKind::prefill);
    }

    [[nodiscard]] constexpr std::string_view route(ResidentAppendKind kind, unsigned rows) const noexcept {
        if (use_tensor(kind, rows)) return cuda_e4m3 ? "cuda-e4m3" : "tensor";
        return retain_bf16() ? "bf16" : "incumbent";
    }
};

} // namespace strix::serve
