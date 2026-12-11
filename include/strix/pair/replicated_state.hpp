#pragma once
#include "strix/fnv.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::pair {

inline constexpr char kReplicatedStateEnv[] = "STRIX_PAIR_STATE_DIGEST";

// Use the existing plan field to agree on the extra collective before it can
// be issued. OFF preserves the historical plan word.
[[nodiscard]] constexpr std::uint64_t replicated_state_plan(std::uint64_t plan, bool enabled) noexcept {
    return enabled ? plan ^ 0x14e7a688316d523bULL : plan;
}

// Diagnostic for canonical replicated bytes at one seam. Rank-owned shards
// have different contents by design and are outside this comparison.
[[nodiscard]] inline std::uint64_t replicated_state_digest(std::span<const std::byte> bytes) noexcept {
    auto digest = host_fnv::word(host_fnv::offset64, bytes.size());
    for (const auto byte : bytes) digest = host_fnv::byte(digest, std::to_integer<unsigned char>(byte));
    return digest;
}

template<class Exchange>
[[nodiscard]] bool exchange_matching_state_digest(std::uint64_t local, Exchange&& exchange) {
    std::uint64_t peer = 0;
    exchange(std::as_bytes(std::span(&local, 1)), std::as_writable_bytes(std::span(&peer, 1)));
    return peer == local;
}

}  // namespace strix::pair
