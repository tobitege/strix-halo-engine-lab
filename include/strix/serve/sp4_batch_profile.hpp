#pragma once

#include "strix/engine_profile.hpp"
#include "strix/profile/decline.hpp"

namespace strix::serve {

// A qualification arm may bypass throughput qualification for cohort width,
// while keeping the device and position band of the pack's workload receipt.
[[nodiscard]] constexpr bool sp4_capacity_covered(std::span<const profile::LadderRow> ladder,
    std::string_view lever, std::string_view device, std::uint64_t positions) noexcept {
    return std::ranges::any_of(ladder, [&](const auto& row) {
        return row.lever == lever && row.value == "sp4t-attn" && row.phase == profile::Phase::decode &&
               row.device == device && profile::ladder_band(positions, profile::ladder_min_context(row),
                   row.max_context, 1U, row.min_lanes, row.max_lanes);
    });
}

[[nodiscard]] inline bool admit_resident_sp4_capacity(profile::Entry& cell,
    std::span<const profile::LadderRow> ladder, std::string_view device, std::uint64_t positions) {
    if (cell.value != "sp4t-attn" || (cell.lever && sp4_capacity_covered(ladder, cell.lever->name, device, positions)))
        return true;
    cell.requested = cell.value;
    cell.value = "0";
    cell.status = profile::Status::off;
    cell.reason = "resident context outside the SP4 pack's qualified device and position band";
    cell.ladder.clear();
    return false;
}

}  // namespace strix::serve
