#pragma once

#include "strix/exec/draft_graph.hpp"
#include "strix/spec/dflash/linears.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::spec::dflash {

struct SoloContextGraphKey {
    exec::DraftGraphShape shape;
    std::uint64_t row_weights;
    std::uint64_t launch_epoch;

    bool operator==(const SoloContextGraphKey&) const = default;
};

[[nodiscard]] constexpr SoloContextGraphKey solo_context_graph_key(
    unsigned proposals, unsigned tap_rows, unsigned block, std::uint64_t target,
    std::uint64_t row_weights, std::uint64_t launch_epoch) noexcept {
    if (row_weights == 0U) return {{proposals, block, target}, 0U, 0U};
    return {{proposals, tap_rows, target}, row_weights, launch_epoch};
}

[[nodiscard]] constexpr bool is_context_projection(std::string_view tensor) noexcept {
    return tensor == "fc.weight" ||
        tensor.ends_with(kLayerLinearNames[static_cast<std::size_t>(LayerLinear::k)]) ||
        tensor.ends_with(kLayerLinearNames[static_cast<std::size_t>(LayerLinear::v)]);
}

[[nodiscard]] constexpr bool is_context_kv(LayerLinear role) noexcept {
    return role == LayerLinear::k || role == LayerLinear::v;
}

[[nodiscard]] constexpr std::uint64_t context_kv_weight_bytes(
    unsigned layers, unsigned kv_width, unsigned hidden) noexcept {
    return std::uint64_t{layers} * kv_width * hidden * 2U * sizeof(std::uint16_t);
}

// The off arm keeps the existing key. BF16 context K/V uses a distinct
// key while preserving the original graph width and launch epoch.
[[nodiscard]] constexpr std::uint64_t context_graph_identity(std::uint64_t target, bool bf16_kv) noexcept {
    return bf16_kv ? target ^ 0x9ca5c37dade546bbULL : target;
}

struct ContextGraphTail {
    unsigned eager_end;
    bool clear_in_graph;
};

// Keep the eager partition. Shape-dependent weights must see the real tail
// width. A forward with no captured context clears before running on stream.
[[nodiscard]] constexpr ContextGraphTail context_graph_tail(
    unsigned begin, unsigned end, unsigned chunk, unsigned block, bool exact_width, bool graph_io) noexcept {
    const auto eager_end = exec::draft_eager_context_end(begin, end, chunk, block);
    return {eager_end, graph_io && eager_end == begin && (!exact_width || eager_end != end)};
}

}  // namespace strix::spec::dflash
