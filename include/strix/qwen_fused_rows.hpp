#pragma once
// The fused-row tensors of the published Qwen4 (qwen4exp) GGUF files, as data for the shared split
// (strix/gguf_fused_rows.hpp). Row orders pinned by receipt (q4_bf16: our split Q8_0 tensors, concatenated in this
// order, are byte-identical to the published fused ones on all 752 comparable tensors and on the 32-tensor MTP
// sidecar): [attn_qkv; attn_gate], [ssm_beta; ssm_alpha], [hc_*_down; hc_*_inject]. Every part keeps the engine's
// own row order (the GDN tiled value-head order is already in both). A file in the split layout is untouched.
#include "strix/gguf_fused_rows.hpp"

#include <array>
#include <filesystem>
#include <utility>

namespace strix::qwen_fused {

inline constexpr std::array<gguf::FusedRowRule, 4> rules{{
    {".attn_qkv_gate.", {{{".attn_qkv.", ""}, {".attn_gate.", "ssm.inner_size"}}}},
    {".ssm_beta_alpha.", {{{".ssm_beta.", "ssm.time_step_rank"}, {".ssm_alpha.", "ssm.time_step_rank"}}}},
    {".hc_attn_down_inject.",
     {{{".hc_attn_down.", "hyper_connection.low_rank"}, {".hc_attn_inject.", "hyper_connection.count"}}}},
    {".hc_ffn_down_inject.",
     {{{".hc_ffn_down.", "hyper_connection.low_rank"}, {".hc_ffn_inject.", "hyper_connection.count"}}}},
}};

// The model header as the engine reads it: the file's tensors with every fused-row tensor replaced by its parts.
// A split-layout file comes back exactly as gguf::read_file returns it (empty receipt).
inline gguf::FileInfo read_model_header(const std::filesystem::path& path, gguf::FusedRowReceipt* receipt = nullptr) {
    auto info = gguf::read_file(path);
    auto split = gguf::split_fused_rows(info, rules);
    if (receipt != nullptr) *receipt = std::move(split);
    return info;
}

// One part of a split model file ("...-0000k-of-0000n.gguf"): the row counts come from the part that carries the
// metadata (`metadata_path`, the first part); the same path for a single file is read_model_header.
inline gguf::FileInfo read_part_header(const std::filesystem::path& path, const std::filesystem::path& metadata_path,
                                       gguf::FusedRowReceipt* receipt = nullptr) {
    if (path == metadata_path) return read_model_header(path, receipt);
    auto info = gguf::read_file(path);
    auto split = gguf::split_fused_rows(info, gguf::read_file(metadata_path), rules);
    if (receipt != nullptr) *receipt = std::move(split);
    return info;
}

}  // namespace strix::qwen_fused
