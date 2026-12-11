#pragma once

#include "strix/serve/json.hpp"
#include "strix/weight/shard_name.hpp"
#include "strix/weight/shard_integrity.hpp"

#include <algorithm>
#include <set>

#include <istream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace strix::weight {

// Model manifests may name external shards. Bindings choose how paths are
// resolved and which additional shards to enumerate.
struct SafetensorsManifest {
    std::map<std::string, std::string> weights;
    std::map<std::string, ShardIntegrity> integrity;

    [[nodiscard]] PackShard shard(const std::filesystem::path& dir, const std::string& name) const {
        const auto found = integrity.find(name);
        return {dir / name, name, found == integrity.end() ? std::nullopt : std::optional{found->second}};
    }
};

inline SafetensorsManifest read_safetensors_manifest(
    std::istream& input, const std::string& path) {
    if (!input) throw std::runtime_error("cannot open " + path);
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > kSafetensorsManifestMaxBytes)
        throw std::runtime_error("safetensors index is not a readable file of at most 64 MiB: " + path);

    std::string text(static_cast<std::size_t>(size), '\0');
    input.seekg(0);
    if (!input.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read " + path);

    const auto json = serve::parse_json_unique(text);
    const auto* weights = json.find("weight_map");
    if (!weights || !weights->is_object()) throw std::runtime_error("invalid weight_map: " + path);
    SafetensorsManifest result;
    std::set<std::string> named;
    for (const auto& [name, value] : weights->as_object()) {
        if (!value.is_string() || value.as_string().empty() || value.as_string().find('\0') != std::string::npos)
            throw std::runtime_error("weight_map." + name + ": invalid shard name in " + path);
        result.weights.emplace(name, value.as_string());
        named.insert(value.as_string());
    }
    const auto* integrity = json.find("shard_integrity");
    if (!integrity) return result;
    if (!integrity->is_object()) throw std::runtime_error("invalid shard_integrity: " + path);
    for (const auto& [name, entry] : integrity->as_object()) {
        const std::string field = "shard_integrity." + name;
        if (!named.contains(name)) throw std::runtime_error(field + ": shard is absent from weight_map");
        const auto* bytes = entry.find("bytes");
        const auto* digest = entry.find("sha256");
        if (!entry.is_object() || entry.as_object().size() != 2 || !bytes || !bytes->is_number() ||
            !digest || !digest->is_string())
            throw std::runtime_error(field + ": expected bytes and sha256");
        const auto declared_bytes = bytes->as_int();
        if (declared_bytes <= 0 || static_cast<std::uint64_t>(declared_bytes) > std::numeric_limits<std::uint64_t>::max() / 8U ||
            bytes->number_source() != std::to_string(declared_bytes))
            throw std::runtime_error(field + ": expected a positive integer size in the SHA-256 range");
        const auto& sha = digest->as_string();
        if (sha.size() != 64 || !std::ranges::all_of(sha, [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            }))
            throw std::runtime_error(field + ": expected a lowercase SHA-256 digest");
        result.integrity.emplace(name, ShardIntegrity{static_cast<std::uint64_t>(declared_bytes), sha});
    }
    return result;
}

}  // namespace strix::weight
