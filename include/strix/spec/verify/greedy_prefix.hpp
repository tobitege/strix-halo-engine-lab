#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GREEDY_HD __host__ __device__
#else
#define STRIX_GREEDY_HD
#endif

namespace strix::spec {

// Select receives a verified row index. Keeping its input emits its target
// selection even when the selection is a correction, EOS or the final bonus.
template<class Select, class Stop>
STRIX_GREEDY_HD constexpr std::size_t greedy_verified_row_count(
    std::size_t drafts, std::size_t limit, Select select, Stop stop) {
    if (limit == 0U) return 0U;
    std::size_t row = 0;
    for (; row < drafts && row + 1U < limit; ++row)
        if (const auto token = select(row); token.first != token.second || stop(token.second)) break;
    return row + 1U;
}

// Candidate i is compared with the target selection preceding its input row.
// The first nonmatching selection remains pending, as does the bonus
// selection after a fully matching window.
inline std::size_t greedy_matching_prefix(std::span<const std::uint32_t> candidates,
                                         std::span<const std::uint32_t> target) {
    const auto mismatch = std::mismatch(candidates.begin(), candidates.end(), target.begin(), target.end());
    return static_cast<std::size_t>(mismatch.first - candidates.begin());
}

struct DeviceWindowStops {
    const std::uint32_t* tokens;
    std::size_t count;

    STRIX_GREEDY_HD constexpr bool operator()(std::uint32_t token) const noexcept {
        for (std::size_t i = 0; i < count; ++i)
            if (tokens[i] == token) return true;
        return false;
    }
};

namespace detail {

struct GreedyRowSelections {
    struct TokenPair { std::uint32_t first, second; };
    const std::uint32_t* candidates;
    const std::uint32_t* target;

    STRIX_GREEDY_HD constexpr TokenPair operator()(std::size_t row) const noexcept {
        return {candidates[row], target[row]};
    }
};

}  // namespace detail

// Rows to keep, including the pending input and the row whose selection ends the prefix. The
// caller bounds the physical rows by its output budget. A stop selection is emitted but is
// never consumed as another input. The final selected row is reserved for the correction or bonus.
inline std::size_t greedy_verified_rows(std::span<const std::uint32_t> candidates,
                                       std::span<const std::uint32_t> target, std::size_t limit,
                                       std::span<const std::uint32_t> stops = {}) {
    limit = std::min(limit, target.size());
    return greedy_verified_row_count(candidates.size(), limit,
        detail::GreedyRowSelections{candidates.data(), target.data()}, DeviceWindowStops{stops.data(), stops.size()});
}

// Read selections lazily. The backend may validate each row as it is read; no
// row after a mismatch or a stop belongs to the committed frontier.
template<class Select, class Stop>
std::size_t greedy_verified_tokens(std::span<const std::uint32_t> candidates, Select select, Stop stop,
                                   std::vector<std::uint32_t>& emitted) {
    emitted.clear();
    for (std::size_t row = 0; row < candidates.size(); ++row) {
        const auto token = select(row);
        emitted.push_back(token);
        if (token != candidates[row]) return row;
        if (stop(token)) return row + 1;
    }
    emitted.push_back(select(candidates.size()));
    return candidates.size();
}

// A matching stop is emitted as the pending selection; its input row is not kept.
inline std::size_t greedy_matching_prefix(std::span<const std::uint32_t> candidates,
                                         std::span<const std::uint32_t> target,
                                         std::span<const std::uint32_t> stops) {
    const auto matching = target.first(greedy_matching_prefix(candidates, target));
    const auto stop = std::find_first_of(matching.begin(), matching.end(), stops.begin(), stops.end());
    return static_cast<std::size_t>(stop - matching.begin());
}

template <class Row, class Projection>
inline std::size_t greedy_matching_prefix(std::span<const Row> candidates, std::span<const std::uint32_t> target,
                                          Projection token) {
    const auto mismatch = std::ranges::mismatch(candidates, target, {}, token);
    return static_cast<std::size_t>(mismatch.in1 - candidates.begin());
}

}  // namespace strix::spec

#undef STRIX_GREEDY_HD
