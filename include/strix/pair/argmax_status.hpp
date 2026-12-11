#pragma once

#include <cstddef>
#include <cstdint>

// Two-rank greedy head over a vocabulary split: every rank computes the (value, id) argmax of its own slice, the pair
// exchanges the candidates once and both ranks keep the larger value (ties -> lower id). A non-finite logit or a
// non-finite checkpoint on one rank is local to that rank's slice, so a rank that threw on it before the exchange left
// its peer waiting inside the collective. The status travels inside the candidate instead: an id that can never be a
// token marks the rank's row as non-finite, it dominates the merge, and both ranks see it after the same exchange and
// fail together before any token is consumed or committed.
//
// Healthy rows never carry the sentinel (vocabularies are far below 2^32 - 1), so the merge result of a healthy pair is
// unchanged bit for bit. Shared by the host and device merges.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_ARGMAX_HD __host__ __device__
#else
#define STRIX_PAIR_ARGMAX_HD
#endif

namespace strix::pair {

inline constexpr std::uint32_t kNonFiniteId = 0xFFFFFFFFU;

// Merge one row in place on either rank: the peer's candidate wins when its value is larger or equal with a lower id;
// a non-finite sentinel on either side is sticky.
STRIX_PAIR_ARGMAX_HD constexpr bool argmax_take_peer(float value, std::uint32_t id, float peer_value, std::uint32_t peer_id) {
    if (id == kNonFiniteId) return false;
    if (peer_id == kNonFiniteId) return true;
    return peer_value > value || (peer_value == value && peer_id < id);
}

// Packed exchange word: id in the high half, value bits in the low half.
STRIX_PAIR_ARGMAX_HD constexpr std::uint64_t argmax_pack(std::uint32_t value_bits, std::uint32_t id, bool nonfinite) {
    return (static_cast<std::uint64_t>(nonfinite ? kNonFiniteId : id) << 32U) | value_bits;
}

// After the exchange: true when any merged row reports a non-finite rank (local or peer).
constexpr bool argmax_any_nonfinite(const std::uint32_t* ids, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r)
        if (ids[r] == kNonFiniteId) return true;
    return false;
}

}  // namespace strix::pair

#undef STRIX_PAIR_ARGMAX_HD
