#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace strix::weight {

// Both words are opaque bits. Their interpretation belongs to the source format.
using RawScalePair = std::array<std::uint16_t, 2>;
static_assert(sizeof(RawScalePair) == 2 * sizeof(std::uint16_t));

struct ScalePairDictionary {
    std::vector<std::uint16_t> indices;  // one index per source group, in order
    std::vector<RawScalePair> table;      // ordered by first occurrence

    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        return indices.size() * sizeof(std::uint16_t) + table.size() * sizeof(RawScalePair);
    }

    [[nodiscard]] RawScalePair pair_at(std::size_t group) const {
        return table.at(indices.at(group));
    }
};

// The grant covers the stored indices and raw table. Weight codes and their other
// metadata stay in the source layout. The returned payload is strictly smaller
// than the original pairs, and the input stays available for a declined build.
[[nodiscard]] inline std::optional<ScalePairDictionary> build_scale_pair_dictionary(
    std::span<const RawScalePair> pairs, std::size_t byte_grant) {
    if (pairs.empty() || pairs.size() > std::numeric_limits<std::size_t>::max() / sizeof(RawScalePair))
        return std::nullopt;
    const auto index_bytes = pairs.size() * sizeof(std::uint16_t);
    if (byte_grant < index_bytes) return std::nullopt;
    const auto raw_bytes = pairs.size() * sizeof(RawScalePair);
    constexpr auto index_capacity = std::size_t{1} + std::numeric_limits<std::uint16_t>::max();
    const auto table_limit = std::min({index_capacity, (byte_grant - index_bytes) / sizeof(RawScalePair),
                                       (raw_bytes - index_bytes - 1) / sizeof(RawScalePair)});
    if (table_limit == 0) return std::nullopt;

    const auto key = [](const RawScalePair& pair) {
        return (std::uint32_t{pair[0]} << 16U) | std::uint32_t{pair[1]};
    };
    ScalePairDictionary dictionary;
    std::unordered_map<std::uint32_t, std::uint16_t> index_by_pair;
    for (const auto& pair : pairs) {
        const auto bits = key(pair);
        if (index_by_pair.contains(bits)) continue;
        if (dictionary.table.size() == table_limit) return std::nullopt;
        index_by_pair.emplace(bits, static_cast<std::uint16_t>(dictionary.table.size()));
        dictionary.table.push_back(pair);
    }
    // Allocate the per-group image only after the census establishes that it fits.
    dictionary.indices.reserve(pairs.size());
    for (const auto& pair : pairs) dictionary.indices.push_back(index_by_pair.at(key(pair)));
    return dictionary;
}

}  // namespace strix::weight
