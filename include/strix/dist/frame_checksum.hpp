#pragma once

#include <cstdint>
#include <span>

namespace strix::dist {

// FNV-1a over the serialized header bytes. Each protocol defines the range
// it includes and where the checksum itself is written.
[[nodiscard]] constexpr std::uint32_t frame_checksum(std::span<const std::uint8_t> bytes) noexcept {
    std::uint32_t hash = 2166136261U;
    for (const auto byte : bytes) hash = (hash ^ byte) * 16777619U;
    return hash;
}

}  // namespace strix::dist
