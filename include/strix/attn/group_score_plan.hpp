#pragma once

namespace strix::attn::group_scan {

inline constexpr unsigned kThreads = 64;
inline constexpr unsigned kAuto = 6;

struct ScorePolicy {
    unsigned rk1_max_pools;
    unsigned rk2_min_pools;
    unsigned rk2_max_rows;
};

struct ScoreLaunch {
    unsigned route = 0, tiles = 0;
    bool operator==(const ScoreLaunch&) const = default;
};

// Forced routes keep their diagnostic numbering. Automatic register blocking
// is eligible for a same-slot window, where rows can share pooled keys.
[[nodiscard]] constexpr ScoreLaunch plan_score(ScorePolicy policy, unsigned route, unsigned rows,
                                               unsigned pools, bool same_slot) noexcept {
    if (pools == 0U) return {};
    if (route == kAuto) {
        route = 1U;
        if (same_slot && rows >= 2U) {
            if (pools <= policy.rk1_max_pools) route = 5U;
            else if (pools >= policy.rk2_min_pools && rows <= policy.rk2_max_rows) route = 3U;
        }
    }
    const unsigned width = (route == 3U || route == 5U) ? 2U * kThreads : kThreads;
    return {route, 1U + (pools - 1U) / width};
}

} // namespace strix::attn::group_scan
