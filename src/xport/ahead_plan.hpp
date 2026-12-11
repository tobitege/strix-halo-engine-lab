#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::xport {

// Schedule the first units before an exchange wait. Later units can reuse
// a bank once every earlier unit has been consumed in stream order.
struct AheadPlan {
    std::uint32_t banks, units, limit;

    [[nodiscard]] constexpr std::uint32_t ahead() const { return std::min({banks, units, limit}); }
    [[nodiscard]] constexpr std::uint32_t bank(std::uint32_t unit) const { return unit % banks; }
};

// The first bank belongs to the incumbent schedule. Charge only extra banks
// to the scratch budget and always leave the first bank available.
[[nodiscard]] constexpr std::uint32_t ahead_banks(std::uint32_t requested, std::uint32_t units,
                                                  std::size_t bank_bytes, std::size_t extra_bytes) {
    const auto wanted = std::max(1U, std::min(requested, units));
    return bank_bytes == 0 ? wanted : 1U + static_cast<std::uint32_t>(
        std::min<std::size_t>(wanted - 1U, extra_bytes / bank_bytes));
}

} // namespace strix::xport
