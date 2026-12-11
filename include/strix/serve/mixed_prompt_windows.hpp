#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::serve {

// Prompt windows: one token budget per step. The running lanes take their rows first (each its pending row plus the
// drafts the row planner bought); waiting prompts fill the rest of the SAME forward as kept verify windows of the
// backend's window width. A window's bits are those of the lane's lone window (the cohort verify's row invariance),
// and the piece boundaries are multiples of the window width from position 0, so a prompt's rows never depend on the
// traffic around it. The route itself is a function of the prompt alone (its length and the request's own output
// mode), never of the live width.
struct MixedWindowPolicy {
    std::uint32_t window_rows = 0;         // rows per piece (the backend's per-lane verify window); < 2 = off
    std::uint64_t max_prompt_rows = 256;   // prompts up to this length take the window route; longer ones keep prefill
    [[nodiscard]] constexpr bool enabled() const noexcept { return window_rows >= 2U && max_prompt_rows != 0U; }
    [[nodiscard]] constexpr bool routes(std::uint64_t prompt_rows) const noexcept {
        return enabled() && prompt_rows != 0U && prompt_rows <= max_prompt_rows;
    }
    // The piece that starts at `read` of a `total`-row prompt: up to the next multiple of window_rows.
    [[nodiscard]] constexpr std::uint32_t piece(std::uint64_t read, std::uint64_t total) const noexcept {
        if (!enabled() || read >= total) return 0U;
        const std::uint64_t end = std::min<std::uint64_t>(total, (read / window_rows + 1U) * window_rows);
        return static_cast<std::uint32_t>(end - read);
    }
    // Whether a prompt still to be served holds a deterministic round's drafts. A window-route prompt rides the drafted
    // forward (the running rows are bought first, the window takes the rest), so only a prefill-route prompt holds.
    [[nodiscard]] constexpr bool holds_drafts(bool window_route) const noexcept { return !enabled() || !window_route; }
    // Rows the row planner leaves unbought while a prompt waits, so sustained draft demand cannot starve it: one
    // window, and only when every running lane still keeps its pending row.
    [[nodiscard]] constexpr std::uint32_t reserve(bool waiting, std::uint32_t budget, std::uint32_t running) const noexcept {
        if (!enabled() || !waiting || budget < running || budget - running < window_rows) return 0U;
        return window_rows;
    }
};

struct MixedWindowCandidate {
    std::uint32_t lane = 0;
    std::uint64_t order = 0;  // admission order
    std::uint64_t read = 0;   // prompt rows already committed
    std::uint64_t total = 0;  // prompt rows
};

struct MixedWindowGrant {
    std::uint32_t lane = 0;
    std::uint32_t rows = 0;
    bool first = false;  // the piece starts the prompt (the lane is reset before it)
    bool final = false;  // the piece ends the prompt: its last row's pick is the first id
};

// WAITING fills what RUNNING left: oldest first, whole pieces only (a piece is never cut by the budget), and the plan
// stops at the first piece that does not fit, so no newer prompt takes rows an older one is waiting for. `room` is
// the forward's rows left after the running lanes; `groups` the lane groups the forward may still carry.
// Returns the granted rows.
inline std::uint64_t plan_mixed_windows(std::span<const MixedWindowCandidate> candidates, const MixedWindowPolicy& policy,
                                         std::uint64_t room, std::uint64_t groups,
                                         std::vector<MixedWindowCandidate>& sorted, std::vector<MixedWindowGrant>& out) {
    out.clear();
    if (!policy.enabled()) return 0U;
    sorted.assign(candidates.begin(), candidates.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.order < b.order; });
    std::uint64_t granted = 0U;
    for (const auto& c : sorted) {
        const auto rows = policy.piece(c.read, c.total);
        if (rows == 0U) continue;
        if (rows > room - granted || out.size() >= groups) break;
        out.push_back({c.lane, rows, c.read == 0U, c.read + rows == c.total});
        granted += rows;
    }
    return granted;
}

}  // namespace strix::serve
