#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace strix::weight {

struct ShardIntegrity {
    std::uint64_t bytes;
    std::string sha256;
};

struct PackShard {
    std::filesystem::path path;
    std::string name;  // exact spelling in the manifest, including aliases
    std::optional<ShardIntegrity> integrity;
};

}  // namespace strix::weight
