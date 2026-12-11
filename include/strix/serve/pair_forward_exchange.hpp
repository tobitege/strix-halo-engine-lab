#pragma once

#include <algorithm>
#include <cstddef>

namespace strix::serve {

// Bound the per-slot staging cost. Large forwards reuse the same channel
// slots for consecutive row slabs and keep each row's arithmetic intact.
inline constexpr std::size_t kPairForwardFrameBytes = 4U * 1024U * 1024U;

struct PairForwardChunks {
    unsigned rows;
    unsigned frame_rows;

    [[nodiscard]] constexpr unsigned count() const {
        return rows == 0 ? 0U : 1U + (rows - 1U) / frame_rows;
    }

    template <class Work>
    constexpr void each(Work&& work) const {
        for (unsigned first = 0; first < rows;) {
            const unsigned size = std::min(frame_rows, rows - first);
            work(first, size);
            first += size;
        }
    }
};

[[nodiscard]] constexpr unsigned pair_forward_frame_rows(unsigned capacity, std::size_t row_bytes) {
    return static_cast<unsigned>(std::min<std::size_t>(capacity, std::max(std::size_t{1}, kPairForwardFrameBytes / row_bytes)));
}

}  // namespace strix::serve
