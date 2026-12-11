#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Retain the last forward's draft-depth budget for lookahead. The next
// scheduler round still decides the actual number of rows it will verify.
[[nodiscard]] constexpr std::uint32_t round_mtp_room(
    std::uint64_t position, std::uint64_t capacity, std::uint32_t width, std::uint32_t max_draft) noexcept {
    if (width <= 1U || position >= capacity) return 0U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>({width - 1U, max_draft, capacity - position - 1U}));
}

// The slot order and one-depth-at-a-time rule are shared by foreground
// proposals and the replicated next-round stage.
template <std::size_t MaxSlots, class Needs, class Draft>
void extend_round_mtp(std::span<const std::uint32_t> rooms, std::size_t pass_rows, Needs&& needs, Draft&& draft) {
    if (rooms.size() > MaxSlots || pass_rows == 0U) throw std::invalid_argument("invalid MTP round extent");
    std::array<std::uint32_t, MaxSlots> slots{};
    for (;;) {
        std::size_t count = 0U;
        for (std::uint32_t slot = 0U; slot < rooms.size(); ++slot)
            if (rooms[slot] != 0U && needs(slot, rooms[slot])) slots[count++] = slot;
        if (count == 0U) return;
        for (std::size_t first = 0U; first < count; first += pass_rows)
            draft(std::span<const std::uint32_t>(slots).subspan(first, std::min(pass_rows, count - first)));
    }
}

}  // namespace strix::serve
