#pragma once
// Geometry of the described Qwen exp models (Qwen3.8 Flash Next, Qwen4-35B-A3B), read from the model spec: the
// generated model_data headers (models/*.toml -> strix-model-gen). Backend-neutral data: the CUDA engine
// (strix/cuda/qwen_exp_shape.hpp, compile-time shapes) and the HIP contract resolver
// (src/qwen_model_description.cpp resolve_gguf_contract) select a model from a GGUF through the ONE selector below.
// Host-only, no device include.
#include <cstdint>
#include <optional>
#include <string_view>

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

namespace strix::qwen {

struct ModelGeometry {
    std::string_view name;           // model spec name
    std::string_view architecture;   // GGUF general.architecture
    std::string_view shape_suffix;   // CUDA: suffix of the compiled-shape build ("" = the default build)
    std::uint32_t hidden;            // residual width (= PLE embed dim)
    std::uint32_t layers;            // target blocks (the MTP block is blk.<layers>)
    std::uint32_t full_interval;     // every full_interval-th block is QSA, the others GDN
    std::uint32_t qsa_heads, qsa_kv_heads, qsa_head_dim;
    std::uint32_t gdn_key_heads, gdn_value_heads, gdn_head_dim, conv_kernel;
    std::uint32_t hc_streams, hc_rank;
    std::uint32_t experts, top_k, ffn, shared_ffn;
    std::uint32_t index_heads, index_head_dim, index_budget, compress_ratio;
    std::uint32_t ple_heads;         // gathered PLE heads (n-gram orders x heads per n-gram)
    std::uint64_t ple_history_hash_base, ple_history_hash_divisor, ple_history_hash_seed;
    std::uint32_t vocab;
    std::uint64_t native_context;    // positions the native rotary covers (rope.original_max; above it: YaRN only)

    [[nodiscard]] constexpr std::uint32_t expanded() const { return hidden * hc_streams; }
    [[nodiscard]] constexpr std::uint32_t gdn_key_width() const { return gdn_key_heads * gdn_head_dim; }
    [[nodiscard]] constexpr std::uint32_t gdn_value_width() const { return gdn_value_heads * gdn_head_dim; }
    [[nodiscard]] constexpr std::uint32_t gdn_conv_channels() const { return 2U * gdn_key_width() + gdn_value_width(); }
    [[nodiscard]] constexpr std::uint32_t gdn_ratio() const { return gdn_value_heads / gdn_key_heads; }
    [[nodiscard]] constexpr bool is_qsa(std::uint32_t layer) const { return (layer + 1U) % full_interval == 0; }
    [[nodiscard]] constexpr std::uint32_t gdn_ordinal(std::uint32_t layer) const { return layer - (layer + 1U) / full_interval; }
    [[nodiscard]] constexpr std::uint32_t qsa_ordinal(std::uint32_t layer) const { return layer / full_interval; }
    [[nodiscard]] constexpr std::uint32_t qsa_layers() const { return layers / full_interval; }
    [[nodiscard]] constexpr std::uint32_t gdn_layers() const { return layers - qsa_layers(); }
    [[nodiscard]] constexpr std::uint32_t qsa_group() const { return qsa_heads / qsa_kv_heads; }
    [[nodiscard]] constexpr std::uint32_t ple_head_dim() const { return hidden / ple_heads; }
    [[nodiscard]] constexpr std::uint32_t index_top_k() const { return index_budget / compress_ratio; }
};

namespace detail {
template <class T> constexpr std::uint32_t u32(T v) { return static_cast<std::uint32_t>(v); }
}  // namespace detail

// One row per described model; every value comes from that model's generated header.
#define STRIX_QWEN_GEOMETRY_ROW(NS, SUFFIX)                                                                          \
    ModelGeometry {                                                                                                  \
        NS::name, NS::source::architecture, SUFFIX, detail::u32(NS::dims::hidden), detail::u32(NS::dims::layers),    \
            detail::u32(NS::attention::full_interval), detail::u32(NS::dims::n_heads),                               \
            detail::u32(NS::dims::n_kv_heads), detail::u32(NS::dims::head_dim), detail::u32(NS::gdn::key_heads),     \
            detail::u32(NS::gdn::value_heads), detail::u32(NS::gdn::key_head_dim), detail::u32(NS::gdn::conv_kernel),\
            detail::u32(NS::hc::count), detail::u32(NS::hc::lowrank), detail::u32(NS::moe::experts),                 \
            detail::u32(NS::moe::top_k), detail::u32(NS::moe::intermediate),                                         \
            detail::u32(NS::moe::shared_intermediate), detail::u32(NS::indexer::n_heads),                            \
            detail::u32(NS::indexer::head_dim), detail::u32(NS::indexer::budget),                                    \
            detail::u32(NS::indexer::compress_ratio), 16U,                                                           \
            static_cast<std::uint64_t>(NS::ple::ngram_vocab_size_base),                                              \
            static_cast<std::uint64_t>(NS::ple::ngram_vocab_divisor),                                                \
            static_cast<std::uint64_t>(NS::ple::ngram_hash_seed), detail::u32(NS::dims::vocab),                      \
            static_cast<std::uint64_t>(NS::rope::original_max)                                                       \
    }

inline constexpr ModelGeometry kFlashNext = STRIX_QWEN_GEOMETRY_ROW(::strix::model_data::qwen3_8_flash_next, "");
inline constexpr ModelGeometry kQwen4_35b = STRIX_QWEN_GEOMETRY_ROW(::strix::model_data::qwen4_35b_a3b, "-qwen4-35b");
#undef STRIX_QWEN_GEOMETRY_ROW

inline constexpr ModelGeometry kGeometries[] = {kFlashNext, kQwen4_35b};

// The described geometry a GGUF names: general.architecture plus <arch>.embedding_length and <arch>.block_count (a
// pack holding the MTP block counts it: layers + 1). An absent width or depth does not exclude a row (the per-key
// GGUF checks report it); nullptr when no row of that architecture fits.
[[nodiscard]] constexpr const ModelGeometry* select_geometry(std::string_view architecture,
                                                             std::optional<std::uint64_t> hidden,
                                                             std::optional<std::uint64_t> blocks) {
    for (const ModelGeometry& g : kGeometries)
        if (g.architecture == architecture && (!hidden || g.hidden == *hidden) &&
            (!blocks || g.layers == *blocks || g.layers + 1U == *blocks))
            return &g;
    return nullptr;
}

}  // namespace strix::qwen
