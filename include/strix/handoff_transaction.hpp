#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::handoff {

struct ManifestCounts {
    std::uint64_t pieces = 0;
    std::uint64_t bytes = 0;
    friend bool operator==(const ManifestCounts&, const ManifestCounts&) = default;
};

// Validate a directory against the transaction before allocating a receive buffer.
[[nodiscard]] inline bool valid_piece_directory(std::span<const std::uint32_t> lengths,
    std::size_t expected_pieces, std::uint64_t advertised_bytes, std::uint64_t max_bytes) noexcept {
    if (lengths.size() != expected_pieces || advertised_bytes > max_bytes) return false;
    for (const auto length : lengths) {
        if (length == 0U || length > advertised_bytes) return false;
        advertised_bytes -= length;
    }
    return advertised_bytes == 0U;
}

// A legacy bp-v1 piece is one region encoded with default 1 MiB blocks.
// Allow two bytes per symbol (the maximum code uses 11 bits) and space for its directory and plane headers.
[[nodiscard]] inline std::uint64_t legacy_bp_piece_limit(std::uint64_t plain_bytes) {
    constexpr std::uint64_t block_bytes = 1U << 20U;
    constexpr std::uint64_t header_bytes = 16U;
    const auto blocks = plain_bytes / block_bytes + (plain_bytes % block_bytes != 0U);
    const auto overhead = header_bytes + (blocks << 13U);
    if (plain_bytes > (std::numeric_limits<std::uint64_t>::max() - overhead) / 2U)
        throw std::length_error("handoff: piece size overflows the wire limit");
    return 2U * plain_bytes + overhead;
}

// Ordered transports use one record for each component, then an empty end record.
class OrderedImportPieces {
public:
    explicit OrderedImportPieces(std::uint32_t expected) : expected_(expected) {}

    void accept(std::uint32_t index) {
        if (index != seen_ || seen_ == expected_)
            throw std::invalid_argument("handoff: unexpected import piece index");
        ++seen_;
    }
    void finish(std::uint64_t end_bytes) const {
        if (seen_ != expected_ || end_bytes != 0U)
            throw std::invalid_argument("handoff: incomplete import or nonempty end record");
    }

private:
    std::uint32_t expected_;
    std::uint32_t seen_ = 0;
};

} // namespace strix::handoff
