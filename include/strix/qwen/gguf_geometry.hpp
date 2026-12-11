#pragma once
// The described Qwen geometry a GGUF header names (strix/qwen/model_geometry.hpp select_geometry over
// general.architecture, <arch>.embedding_length and <arch>.block_count). The HIP contract resolver
// (src/qwen_model_description.cpp resolve_gguf_contract) and the command-line context admission
// (native_rotary_extent) read the file through this one function. Host-only.
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>

#include "strix/gguf_reader.hpp"
#include "strix/qwen/model_geometry.hpp"

namespace strix::qwen {

[[nodiscard]] inline std::optional<std::uint64_t> gguf_unsigned(const gguf::FileInfo& file, const std::string& key) {
    const auto* e = file.find_metadata(key);
    if (!e) return std::nullopt;
    switch (e->type) {
    case gguf::ValueType::uint8: case gguf::ValueType::uint16: case gguf::ValueType::uint32: case gguf::ValueType::uint64:
    case gguf::ValueType::int8: case gguf::ValueType::int16: case gguf::ValueType::int32: case gguf::ValueType::int64:
        break;
    default:
        return std::nullopt;
    }
    if (e->unsigned_value) return *e->unsigned_value;
    if (e->signed_value && *e->signed_value >= 0) return static_cast<std::uint64_t>(*e->signed_value);
    return std::nullopt;
}

// nullptr when the header names no architecture or no described row of it fits.
[[nodiscard]] inline const ModelGeometry* select_geometry(const gguf::FileInfo& file) {
    const auto* arch = file.find_metadata("general.architecture");
    if (!arch || arch->type != gguf::ValueType::string || !arch->string_value) return nullptr;
    const std::string prefix = *arch->string_value + ".";
    return select_geometry(*arch->string_value, gguf_unsigned(file, prefix + "embedding_length"),
                           gguf_unsigned(file, prefix + "block_count"));
}

// The native rotary extent of the model file, for context admission before the contract is resolved. A path that
// is not a readable GGUF, or names no described geometry, keeps the default contract's extent (Flash Next): the
// contract resolution that follows refuses such a file on its own.
[[nodiscard]] inline std::uint64_t native_rotary_extent(const std::filesystem::path& model_path) {
    std::error_code error;
    if (model_path.empty() || !std::filesystem::is_regular_file(model_path, error)) return kFlashNext.native_context;
    try {
        if (const auto* geometry = select_geometry(gguf::read_file(model_path))) return geometry->native_context;
    } catch (const std::exception&) {
    }
    return kFlashNext.native_context;
}

}  // namespace strix::qwen
