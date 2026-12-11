#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strix::spec {

template <class Row, class Transaction>
[[nodiscard]] std::vector<Row> target_rows(Transaction& transaction, std::uint64_t position, std::uint32_t anchor,
                                           std::span<const std::uint32_t> drafts, std::uint64_t stream,
                                           std::uint64_t generation) {
    std::vector<Row> rows(drafts.size() + 1);
    rows[0] = {stream, generation, position, anchor, &transaction, 0, true};
    for (std::size_t i = 1; i < rows.size(); ++i)
        rows[i] = {stream, generation, position + i, drafts[i - 1], &transaction, static_cast<std::uint32_t>(i), true};
    return rows;
}

template <class Check, class Better>
[[nodiscard]] std::vector<std::uint32_t> target_greedy_rows(std::span<const float> logits, std::size_t rows,
                                                          std::uint32_t vocabulary, Check check, Better better) {
    std::vector<std::uint32_t> greedy(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        float best = -std::numeric_limits<float>::infinity();
        for (std::uint32_t id = 0; id < vocabulary; ++id) {
            const float value = logits[row * vocabulary + id];
            check(value);
            if (better(value, id, best, greedy[row])) {
                best = value;
                greedy[row] = id;
            }
        }
    }
    return greedy;
}

// Copy only the retained prefix. Publication remains the caller's responsibility.
inline void retain_target_taps(std::span<const float> taps, std::size_t width, std::uint32_t rows,
                               std::uint64_t position, std::vector<float>& retained,
                               std::vector<std::uint64_t>& positions) {
    const auto prefix = taps.first(std::size_t{rows} * width);
    retained.assign(prefix.begin(), prefix.end());
    for (std::uint32_t row = 0; row < rows; ++row) positions.push_back(position + row);
}

}  // namespace strix::spec
