#pragma once
#include "dist_crc32c_vector.hpp"
#include "strix/dist/communicator.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::xport {

// For large CRC pieces use the same polynomial with the CPU's vector provider.
inline std::uint32_t bulk_crc32c(std::span<const std::byte> bytes) noexcept {
#if defined(__x86_64__)
    static const bool vector = dist::detail::crc32c_vector_available();
    if (vector && bytes.size() >= 1024U) return dist::detail::crc32c_vector(bytes);
#endif
    return dist::crc32c(bytes);
}

}  // namespace strix::xport
