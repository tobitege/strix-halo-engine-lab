#pragma once
// Scheduling rule of image prompts on the CUDA Qwen cohort (Prefill::image_boundary): a prefill block or verify window
// with rows of a session below its image prompt's boundary holds no other session (the block reads that session's
// gathered rotary table and splice), so such a session prefills and decodes alone and eager until its rows reach the
// boundary; from there it is native bit for bit and joins prompt groups, cohort windows and graphs like a text session.
// Text sessions (boundary 0) are never split. Pure host logic: the server and the host test share it.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::cuda::qwen_image_cohort {

// True while rows from `position` on are still under the session's overrides (boundary 0: a text session).
[[nodiscard]] constexpr bool below(std::uint64_t boundary, std::uint64_t position) noexcept { return position < boundary; }

// The windows of one cohort decode step: entries (indices into the cohort, in order) below their boundary each alone;
// every other entry together in one shared window, listed first. A cohort with no entry below its boundary stays one
// window, unchanged.
[[nodiscard]] inline std::vector<std::vector<std::size_t>> windows(std::span<const std::uint64_t> boundary,
                                                                   std::span<const std::uint64_t> position) {
    if (boundary.size() != position.size()) throw std::invalid_argument("image cohort: boundary and position counts differ");
    std::vector<std::vector<std::size_t>> out;
    std::vector<std::size_t> shared;
    std::vector<std::size_t> solo;
    for (std::size_t i = 0; i < boundary.size(); ++i) (below(boundary[i], position[i]) ? solo : shared).push_back(i);
    if (!shared.empty()) out.push_back(std::move(shared));
    for (const auto i : solo) out.push_back({i});
    return out;
}

// Whether a prefill chunk starting at `from` may share a prompt group with other sessions.
[[nodiscard]] constexpr bool groupable(std::uint64_t boundary, std::uint64_t from) noexcept { return !below(boundary, from); }

}  // namespace strix::cuda::qwen_image_cohort
