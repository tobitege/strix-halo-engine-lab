#pragma once

#include "strix/gguf_reader.hpp"

#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace strix::qwen::q8_planes4 {

inline bool gdn_tensor(std::string_view name) {
    constexpr std::string_view prefix = "blk.";
    if (!name.starts_with(prefix)) return false;
    name.remove_prefix(prefix.size());
    const auto separator = name.find('.');
    if (separator == 0U || separator == std::string_view::npos ||
        name.substr(0, separator).find_first_not_of("0123456789") != std::string_view::npos) return false;
    const auto role = name.substr(separator + 1U);
    return role == "attn_qkv.weight" || role == "attn_gate.weight" || role == "ssm_out.weight";
}

// The wire type remains available to the format admission layer. The execution
// manifest describes the Q8_0 bytes published by the model residency owner.
inline std::size_t admit(gguf::FileInfo& info) {
    std::size_t prepared = 0;
    for (auto& tensor : info.tensors) {
        if (tensor.ggml_type != gguf::type_strix_q8_0_planes4) continue;
        const auto* architecture = info.find_metadata("general.architecture");
        if (!architecture || architecture->string_value != "qwen4exp" || !gdn_tensor(tensor.name))
            throw std::invalid_argument("Q8 planes4 requires a Qwen4 GDN projection: " + tensor.name);
        tensor.ggml_type = 8U;
        tensor.source_q8_layout = q8_decode::Layout::planes4;
        ++prepared;
    }
    return prepared;
}

}  // namespace strix::qwen::q8_planes4
