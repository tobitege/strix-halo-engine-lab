#pragma once

#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::moe {

// Shared-expert down widths (moe.shared_intermediate of each described model that binds the HIP shared-expert
// launcher) with a compile-time narrow R8 A8 member: its Q8 chain holds exactly width / 32 blocks instead of the
// runtime-width chain. Same dot4 products, ascending block FMA chain and gated BF16 store as the runtime-width
// site, so the narrow member is bit-identical to it. A width outside this list takes the runtime-width site.
inline constexpr std::uint32_t shared_down_narrow_widths[] = {
    model::narrow<std::uint32_t>(model_data::qwen3_8_flash_next::moe::shared_intermediate),
    model::narrow<std::uint32_t>(model_data::qwen4_35b_a3b::moe::shared_intermediate),
};
inline constexpr std::size_t shared_down_narrow_width_count =
    sizeof(shared_down_narrow_widths) / sizeof(shared_down_narrow_widths[0]);

// The narrow chain needs whole 64-wide A8 pairs and fewer than 32 blocks (dense_a8_chain_blocks_of).
[[nodiscard]] constexpr bool shared_down_narrow_width_fits(std::uint64_t width) {
    return width != 0U && width % 64U == 0U && width < 1024U;
}
// Index i is the first occurrence of its width (models that share a width share one instance).
[[nodiscard]] constexpr bool shared_down_narrow_first(std::size_t i) {
    for (std::size_t j = 0; j < i; ++j)
        if (shared_down_narrow_widths[j] == shared_down_narrow_widths[i]) return false;
    return true;
}
[[nodiscard]] constexpr bool shared_down_narrow_admits(std::uint64_t width) {
    for (const auto w : shared_down_narrow_widths)
        if (w == width) return true;
    return false;
}
[[nodiscard]] constexpr bool shared_down_narrow_widths_fit() {
    for (const auto w : shared_down_narrow_widths)
        if (!shared_down_narrow_width_fits(w)) return false;
    return true;
}
static_assert(shared_down_narrow_widths_fit(), "a described shared-expert width does not fit the narrow R8 chain");

}  // namespace strix::moe
