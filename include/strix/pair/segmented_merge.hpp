#pragma once

#include "strix/exec/cohort_limits.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::pair {

template <std::size_t MaxRows, class Row, class Control>
inline constexpr std::size_t segmented_merge_bytes =
    MaxRows * (sizeof(unsigned) + sizeof(Control) + sizeof(Row));

// Exchange all slices of one forward in one frame. The slices partition the
// packed rows and retain their own control words (e.g. log-sum-exp per window).
// With one slice the frame is simply [control][rows], as in the scalar path.
template <std::size_t MaxRows, class Row, class Control, class Exchange, class Merge>
void exchange_segmented_merge(std::span<Row> rows, std::span<Control> controls, std::span<const unsigned> ends,
                              Exchange&& exchange, Merge&& merge) {
    static_assert(std::is_trivially_copyable_v<Row> && std::is_trivially_copyable_v<Control>);
    if (rows.empty() || rows.size() > MaxRows || ends.empty() || ends.size() != controls.size() ||
        ends.back() != rows.size())
        throw std::invalid_argument("segmented merge: invalid frame shape");
    unsigned first = 0;
    for (const unsigned end : ends) {
        if (end <= first) throw std::invalid_argument("segmented merge: empty or out-of-order slice");
        first = end;
    }

    const auto geometry = ends.size() > 1 ? std::as_bytes(ends) : std::span<const std::byte>{};
    const auto ctl = std::as_bytes(controls);
    const auto picks = std::as_bytes(rows);
    std::array<std::byte, segmented_merge_bytes<MaxRows, Row, Control>> tx, rx;
    if (!geometry.empty()) std::memcpy(tx.data(), geometry.data(), geometry.size());
    std::memcpy(tx.data() + geometry.size(), ctl.data(), ctl.size());
    const auto row_offset = geometry.size() + ctl.size();
    std::memcpy(tx.data() + row_offset, picks.data(), picks.size());
    const auto bytes = row_offset + picks.size();
    exchange(std::span<const std::byte>(tx).first(bytes), std::span(rx).first(bytes));

    if (!std::equal(geometry.begin(), geometry.end(), rx.begin()))
        throw std::runtime_error("segmented merge: peer slice geometry differs");
    std::array<Control, MaxRows> peer_controls;
    std::array<Row, MaxRows> peer_rows;
    std::memcpy(peer_controls.data(), rx.data() + geometry.size(), ctl.size());
    std::memcpy(peer_rows.data(), rx.data() + row_offset, picks.size());
    first = 0;
    for (std::size_t i = 0; i < ends.size(); ++i) {
        const auto count = ends[i] - first;
        merge(rows.subspan(first, count), controls[i],
              std::span<const Row>(peer_rows).subspan(first, count), peer_controls[i]);
        first = ends[i];
    }
}

// Keep ordinary decode frames on the small stack path.
template <class Row, class Control, class Exchange, class Merge>
void exchange_segmented_merge(std::span<Row> rows, std::span<Control> controls, std::span<const unsigned> ends,
                              Exchange&& exchange, Merge&& merge) {
    if (rows.size() <= 8U)
        exchange_segmented_merge<8U>(rows, controls, ends, exchange, merge);
    else
        exchange_segmented_merge<exec::kCohortTableMaxRows>(rows, controls, ends, exchange, merge);
}

}  // namespace strix::pair
