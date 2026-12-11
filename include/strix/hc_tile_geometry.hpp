#pragma once
// HC tile geometry of the HIP deferred-normalization and next-tile prefetch mixers: every extent those mixers
// check (the stream-flattened width, the normalized slice, the low-rank vector, the Q8_0 down pack, the F32
// inject rows and the mixer count) derives from the model's hidden size, stream count, low rank and layer count.
// The tile shape the kernels are built for is the HC geometry of the model description
// (models/qwen3.8-flash-next.toml through strix/model_data/qwen3_8_flash_next.hpp); a model with another hidden
// size, stream count or low rank is declined.
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"

#include <cstdint>

namespace strix::hc_tile {

struct Geometry {
    std::uint64_t hidden = 0;
    std::uint64_t streams = 0;
    std::uint64_t rank = 0;
    std::uint64_t layers = 0;

    // Streams * Hidden: the flattened stream width of the norm, down and inject tensors.
    [[nodiscard]] constexpr std::uint64_t width() const noexcept { return streams * hidden; }
    // One attention and one MLP mixer per layer, then the final mixer.
    [[nodiscard]] constexpr std::uint64_t mixers() const noexcept { return 2U * layers + 1U; }
    // Seen-table key of the final mixer (after the 2 * layers per-layer keys).
    [[nodiscard]] constexpr std::uint64_t final_key() const noexcept { return 2U * layers; }
    // F32 normalized slice of the flattened width.
    [[nodiscard]] constexpr std::uint64_t normalized_bytes() const noexcept { return width() * 4U; }
    // F32 low-rank vector.
    [[nodiscard]] constexpr std::uint64_t low_bytes() const noexcept { return rank * 4U; }
    // Q8_0 down pack: rank rows of width / 32 blocks of 34 bytes.
    [[nodiscard]] constexpr std::uint64_t down_bytes() const noexcept { return width() / 32U * 34U * rank; }
    // F32 inject rows: streams rows of the flattened width.
    [[nodiscard]] constexpr std::uint64_t inject_bytes() const noexcept { return width() * streams * 4U; }

    friend constexpr bool operator==(const Geometry&, const Geometry&) = default;
};

[[nodiscard]] constexpr Geometry of(const ModelContract& model) noexcept {
    return {model.hidden_size, model.hc_count, model.hc_lowrank, model.hidden_layers};
}

namespace detail {
namespace described = model_data::qwen3_8_flash_next;
static_assert(described::dims::hidden > 0 && described::hc::count > 0 && described::hc::lowrank > 0 &&
              described::dims::layers > 0);
}  // namespace detail

// The tile shape the HIP deferred-norm and next-tile kernels are built for (their fixed register/LDS layout).
inline constexpr Geometry kernel{static_cast<std::uint64_t>(detail::described::dims::hidden),
                                 static_cast<std::uint64_t>(detail::described::hc::count),
                                 static_cast<std::uint64_t>(detail::described::hc::lowrank),
                                 static_cast<std::uint64_t>(detail::described::dims::layers)};
static_assert(kernel.width() % 32U == 0U && kernel.rank % 32U == 0U);

// The kernels take the per-mixer tile shape (hidden, streams, rank) of `kernel`, and the HIP next-tile prefetch
// variant is registered for the kernel's layer count only (hip_hyper_mix_launcher.hip kHcPrefetchLayers); every
// other geometry is declined here, so the catalog, the planner and the launcher admit the same models.
[[nodiscard]] constexpr bool kernel_admits(const Geometry& g) noexcept {
    return g.hidden == kernel.hidden && g.streams == kernel.streams && g.rank == kernel.rank && g.layers == kernel.layers;
}

}  // namespace strix::hc_tile
