#pragma once

#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strix::spec {

struct ProposalRoom {
    std::uint64_t tokens_left;
    std::uint64_t positions_after_anchor;
    std::uint32_t verify_window;
    std::uint32_t draft_cap;
    bool reads_logits;
};

[[nodiscard]] inline std::uint32_t round_proposal_room(ProposalRoom limits) {
    if (limits.reads_logits || limits.tokens_left <= 1 || limits.verify_window <= 1) return 0;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        {limits.draft_cap, limits.tokens_left - 1, limits.positions_after_anchor, limits.verify_window - 1}));
}

// Spend draft rows in depth order. Rotation shares incomplete depths across
// rounds. Lanes that cannot use their share leave it for the other lanes.
inline void cap_round_proposal_rooms(std::vector<std::uint32_t>& rooms, std::vector<std::uint32_t>& scratch,
                                     std::uint32_t budget, std::size_t rotation) {
    if (std::accumulate(rooms.begin(), rooms.end(), std::uint64_t{0}) <= budget) return;
    scratch.assign(rooms.size(), 0U);
    for (std::uint32_t depth = 0; budget != 0U; ++depth) {
        for (std::size_t at = 0; at < rooms.size() && budget != 0U; ++at) {
            const auto lane = (rotation + at) % rooms.size();
            if (rooms[lane] <= depth) continue;
            ++scratch[lane];
            --budget;
        }
    }
    rooms.swap(scratch);
}

}  // namespace strix::spec
