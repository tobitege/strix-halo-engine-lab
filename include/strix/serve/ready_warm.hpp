#pragma once
// Ready-time warm prompt: ONE rule for every served engine (backend-neutral, host only).
//
// A server warms its prompt path before READY with one dummy prompt so the first request does not pay first-use work
// (allocations sized by rows, per-shape setup, first launches, first page touches). A short dummy prompt warms only the
// short-prompt route: when the engine admits long prompts to a separate band route (other options, other buffers, other
// kernels), the FIRST long request is that route's first run and pays all of its first-use work (measured on the
// DeepSeek pair, FAST, 7,994 tokens: first request 6.44 s, second 5.27 s; the warm-up ran 64 rows on the short route).
//
// ready_warm_plan picks the dummy prompt: inside the band, at the rows where the engine's row-sized persistent state
// stops growing (`cover`), bounded by the band, the prefill capacity and the context; on a grid of 8 rows. Without a
// band (or when the band starts above what the capacity holds) it keeps the engine's short warm prompt (`small`).
// The dummy prompt's result is discarded; a warm-up never changes an output (the engine states why: rows independent,
// state reset after the dummy run). Only when the work happens moves: before READY instead of inside the first request.
//
// Switch STRIX_SERVE_WARM_PROMPT_ROWS (read by the binding, parsed here): unset = this rule; "0" = the incumbent short
// warm prompt (`small` rows, short route); N = N rows (bounded by capacity and context; the band route when the band
// covers N).
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::serve {

struct ReadyWarmShape {
    std::uint32_t band_min = 0, band_max = 0;  // the served long-prompt route's band (band_max 0: the engine has none)
    std::uint32_t capacity = 0;                // rows the prefill holds in one piece
    std::uint32_t context = 0;                 // positions of a sequence
    std::uint32_t cover = 0;                   // rows where the engine's row-sized persistent state stops growing (0: none)
    std::uint32_t small = 0;                   // the engine's short warm prompt (short route)
    std::uint32_t min_rows = 1;                // the smallest prompt the engine's prefill accepts
};

struct ReadyWarmPlan {
    std::uint32_t rows = 0;   // dummy prompt tokens (0: no prefill warm-up)
    bool band = false;        // the dummy prompt is inside the band (the binding sends it through the band route)
    const char* reason = "";  // receipt word
};

inline constexpr std::uint32_t kReadyWarmUnset = 0xFFFFFFFFU;

// "": unset; "0": incumbent; digits: explicit rows. Anything else is refused (a typo must not silently warm nothing).
[[nodiscard]] inline std::uint32_t parse_ready_warm_rows(const char* raw) {
    if (raw == nullptr || *raw == '\0') return kReadyWarmUnset;
    std::uint64_t v = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument(std::string("STRIX_SERVE_WARM_PROMPT_ROWS: not a row count: ") + raw);
        v = v * 10U + static_cast<std::uint64_t>(*p - '0');
        if (v >= kReadyWarmUnset) throw std::invalid_argument(std::string("STRIX_SERVE_WARM_PROMPT_ROWS: too large: ") + raw);
    }
    return static_cast<std::uint32_t>(v);
}

[[nodiscard]] constexpr ReadyWarmPlan ready_warm_plan(const ReadyWarmShape& s, std::uint32_t requested = kReadyWarmUnset) noexcept {
    const std::uint32_t limit = s.capacity < s.context ? s.capacity : s.context;
    const auto in_band = [&](std::uint32_t rows) { return s.band_max != 0U && rows >= s.band_min && rows <= s.band_max; };
    const auto finish = [&](std::uint32_t rows, const char* reason) {
        if (rows == 0U || rows < s.min_rows) return ReadyWarmPlan{0U, false, "below-min-rows"};
        return ReadyWarmPlan{rows, in_band(rows), reason};
    };
    const auto incumbent = [&](const char* reason) { return finish(s.small < limit ? s.small : limit, reason); };
    if (requested == 0U) return incumbent("off-switch");
    if (requested != kReadyWarmUnset) return finish(requested < limit ? requested : limit, "explicit");
    if (s.band_max == 0U) return incumbent("no-band");
    const std::uint32_t top = s.band_max < limit ? s.band_max : limit;
    if (s.band_min > top) return incumbent("band-above-capacity");
    std::uint32_t want = s.cover > s.band_min ? s.cover : s.band_min;
    if (want > top) want = top;
    const std::uint32_t grid = want / 8U * 8U;
    return finish(grid >= s.band_min ? grid : want, "band");
}

}  // namespace strix::serve
