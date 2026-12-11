#pragma once

#include "strix/deploy/footprint.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_small.hpp"
#include "strix/session/kv_row_append.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <algorithm>
#include <array>

namespace strix::inkling2::small {
namespace data = model_data::inkling2_small;
namespace dims = data::dims;
namespace packed = weight::microscaled;

template <packed::MatrixFormat Format>
constexpr std::uint64_t expert_layer_bytes() {
    using Operand = packed::PackedOperand<Format>;
    constexpr auto hidden = model::narrow<unsigned>(dims::hidden);
    constexpr auto ffn = model::narrow<unsigned>(dims::ffn);
    static_assert(hidden % Operand::kBlockColumns == 0 && ffn % Operand::kBlockColumns == 0);
    // Two interleaved gate/up rows per channel, and one down projection.
    return dims::experts * (2U * ffn * Operand::row_bytes(hidden) + hidden * Operand::row_bytes(ffn));
}

inline constexpr std::uint64_t kNvfp4LayerBytes = expert_layer_bytes<packed::MatrixFormat::nvfp4>();
inline constexpr std::uint64_t kMxfp8LayerBytes = expert_layer_bytes<packed::MatrixFormat::mxfp8>();
inline constexpr auto kCheckpointBytes = model::narrow<std::uint64_t>(data::assets::checkpoint_tensor_bytes);
inline constexpr auto kRemainderBytes = kCheckpointBytes -
    (data::moe::mxfp8_first * kNvfp4LayerBytes + (dims::layers - data::moe::mxfp8_first) * kMxfp8LayerBytes);

static_assert(kRemainderBytes < kCheckpointBytes);
static_assert(dims::kv_width == dims::kv_heads * dims::head_dim);
static_assert(0 < data::memory::pair_cut && data::memory::pair_cut < dims::layers &&
              data::memory::pair_cut % data::schedule::residual_block_layers == 0);

// Checkpoint payload and state estimate. This provider is registered for host planning only.
class Footprints final : public deploy::FootprintProvider {
public:
    std::string model() const override { return std::string(data::name); }
    std::vector<std::string> topologies() const override { return {"single", "pipeline"}; }
    std::vector<deploy::Format> formats(const std::string&) const override { return {{"native", "native"}}; }

    deploy::Footprint footprint(const deploy::Spec&, const deploy::Candidate& candidate, std::uint32_t rank) const override {
        if (candidate.context > model::narrow<unsigned>(dims::context))
            throw std::invalid_argument("context exceeds the Inkling 2 Small limit");
        const bool pair = candidate.topology == "pipeline";
        if (candidate.ranks != (pair ? 2U : 1U) || rank >= candidate.ranks)
            throw std::invalid_argument("Inkling 2 Small planning requires one node or exactly two pipeline ranks");

        constexpr auto layers = model::narrow<unsigned>(dims::layers);
        constexpr auto cut = model::narrow<unsigned>(data::memory::pair_cut);
        constexpr auto chunk = model::narrow<unsigned>(data::memory::prefill_rows);
        constexpr auto kv = model::narrow<unsigned>(dims::kv_width);
        constexpr auto hidden = model::narrow<unsigned>(dims::hidden);
        constexpr auto window = model::narrow<unsigned>(dims::window);
        const auto first = rank == 0 ? 0U : cut;
        const auto end = pair && rank == 0 ? cut : layers;
        const auto rows = std::min(candidate.context, chunk);

        deploy::Footprint result;
        std::uint64_t history = 0;
        // Includes unassigned tensor payload (and NVFP4 outer scales). Charge the entire remainder on each rank.
        result.weights = kRemainderBytes;
        result.workspace = data::memory::workspace_bytes_per_rank;
        for (auto layer = first; layer < end; ++layer) {
            result.weights += layer < data::moe::mxfp8_first ? kNvfp4LayerBytes : kMxfp8LayerBytes;
            const auto& global = data::attention::global_layers;
            const bool full = std::ranges::binary_search(global, layer);
            const auto state = session::make_visit_cache_layout(candidate.context, rows, kv, full ? 0U : window,
                std::array{kv, kv, hidden, hidden}, model::narrow<unsigned>(dims::conv_taps - 1));
            result.kv_total += state.kv_bytes();
            for (std::size_t stream = 0; stream < state.stream_count; ++stream)
                history += state.convolution_elements(stream) * sizeof(float);
        }
        result.extra.emplace_back("short_conv_history", history);
        // Two seam buffers sized for the embedding, completed block vectors and current residual.
        if (pair) result.staging = 2ULL * rows * (cut / data::schedule::residual_block_layers + 2U) * hidden * sizeof(float);
        return result;
    }
};
} // namespace strix::inkling2::small
