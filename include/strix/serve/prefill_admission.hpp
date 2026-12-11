#pragma once

#include "strix/serve/json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace strix::serve {

// Startup vote payload shared by paired servers. A zero MemAvailable denotes an absent measurement.
struct PrefillRowVote {
    std::uint64_t value = 0;
    std::uint64_t mem_available = 0;
};
static_assert(sizeof(PrefillRowVote) == 16U);

struct PrefillAdmission {
    std::array<PrefillRowVote, 2> ranks{};  // admitted row limit, in rank order
    std::uint64_t requested = 0;
    std::uint64_t admitted = 0;

    void record_decline(Json& out, std::string_view lever) const {
        if (requested <= admitted) return;
        Json decline = Json::object();
        decline.set("lever", Json(lever));
        decline.set("reason", Json("pair-prefill-row-capacity"));
        decline.set("requested_rows", Json(requested));
        decline.set("admitted_rows", Json(admitted));
        Json limiting = Json::array();
        for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
            const auto& vote = ranks[rank];
            if (vote.value >= requested) continue;
            Json row = Json::object();
            row.set("rank", Json(static_cast<std::uint64_t>(rank)));
            row.set("admitted_rows", Json(vote.value));
            row.set("mem_available_gib", vote.mem_available == 0U ? Json{} : Json(static_cast<double>(vote.mem_available) / 1073741824.0));
            limiting.push(std::move(row));
        }
        decline.set("limiting_ranks", std::move(limiting));
        const auto* prior = out.find("declined_levers");
        Json declined(prior && prior->is_array() ? prior->as_array() : Json::Array{});
        declined.push(std::move(decline));
        out.set("declined_levers", std::move(declined));
    }
};

}  // namespace strix::serve
