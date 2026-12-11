#pragma once

#include "strix/cuda/qwen_exp_shape.hpp"
#include "strix/gguf_reader.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::cuda::qwen_exp {
namespace detail {

inline std::optional<std::uint64_t> geometry_integer(const gguf::FileInfo& header, const std::string& key) {
    const auto* entry = header.find_metadata(key);
    if (!entry) return {};
    if (entry->unsigned_value) return entry->unsigned_value;
    if (entry->signed_value && *entry->signed_value >= 0)
        return static_cast<std::uint64_t>(*entry->signed_value);
    throw std::invalid_argument("Qwen GGUF geometry key " + key + " requires a nonnegative integer");
}

} // namespace detail

// Continuation shards may omit the metadata. Every dimension that is present must
// agree with the selected model, including the optional packed predictor block.
inline void validate_model_geometry(const gguf::FileInfo& header, const ModelGeometry& model) {
    if (const auto* arch = header.find_metadata("general.architecture");
        arch && (!arch->string_value || *arch->string_value != model.architecture))
        throw std::invalid_argument("Qwen GGUF architecture differs from the selected model");

    const std::string prefix = std::string(model.architecture) + ".";
    const auto nextn = detail::geometry_integer(header, prefix + "nextn_predict_layers");
    const auto blocks = detail::geometry_integer(header, prefix + "block_count");
    if (nextn.value_or(0) > 1 || (blocks && *blocks != model.layers && *blocks != model.layers + nextn.value_or(0)))
        throw std::invalid_argument("Qwen GGUF block count differs from the selected model");
    const std::pair<const char*, std::uint32_t> dimensions[] = {
        {"embedding_length", model.hidden}, {"vocab_size", model.vocab},
        {"full_attention_interval", model.full_interval},
        {"attention.full_attention_interval", model.full_interval},
        {"attention.head_count", model.qsa_heads}, {"attention.head_count_kv", model.qsa_kv_heads},
        {"attention.key_length", model.qsa_head_dim}, {"attention.value_length", model.qsa_head_dim},
        {"expert_count", model.experts}, {"expert_used_count", model.top_k},
        {"expert_feed_forward_length", model.ffn}, {"expert_shared_feed_forward_length", model.shared_ffn},
        {"ssm.conv_kernel", model.conv_kernel}, {"ssm.state_size", model.gdn_head_dim},
        {"ssm.group_count", model.gdn_key_heads}, {"ssm.time_step_rank", model.gdn_value_heads},
        {"ssm.inner_size", model.gdn_value_width()},
        {"indexer.head_count", model.index_heads}, {"indexer.head_dim", model.index_head_dim},
        {"indexer.top_k", model.index_budget}, {"indexer.compress_ratio", model.compress_ratio},
    };
    for (const auto& [suffix, expected] : dimensions) {
        const auto key = prefix + suffix;
        if (const auto value = detail::geometry_integer(header, key); value && *value != expected)
            throw std::invalid_argument("Qwen GGUF geometry " + key + " is " + std::to_string(*value) +
                                        ", expected " + std::to_string(expected));
    }
}

// Select the geometry row generated from the TOML using the first GGUF shard.
[[nodiscard]] inline const ModelGeometry& model_geometry(const gguf::FileInfo& header) {
    const auto* arch = header.find_metadata("general.architecture");
    if (!arch || !arch->string_value)
        throw std::invalid_argument("Qwen GGUF requires a general.architecture value");
    const std::string prefix = *arch->string_value + ".";
    const auto hidden = detail::geometry_integer(header, prefix + "embedding_length");
    const auto blocks = detail::geometry_integer(header, prefix + "block_count");
    const auto* shape = hidden && blocks ? shape_for(*arch->string_value, *hidden, *blocks) : nullptr;
    if (!shape) throw std::invalid_argument("Qwen GGUF architecture, width and depth have no described CUDA geometry");
    validate_model_geometry(header, *shape);
    return *shape;
}

} // namespace strix::cuda::qwen_exp
