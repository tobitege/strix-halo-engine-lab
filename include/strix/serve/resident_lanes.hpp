#pragma once

#include "strix/attn/decode_plan.hpp"
#include "strix/exec/step_lanes.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::serve {

// Directory entries per slot. The keys entry holds the page table for paged KV.
inline constexpr std::uint32_t kResidentLaneKeys = 0U;
inline constexpr std::uint32_t kResidentLaneValues = 1U;
inline constexpr std::uint32_t kResidentLaneHistory = 2U;
inline constexpr std::uint32_t kResidentLaneTape = 3U;
inline constexpr std::uint32_t kResidentLaneDraftTaps = 4U;
inline constexpr std::uint32_t kResidentLaneStates = 5U;

// The device lanes of a cohort decode program (step block + slot directory) and the host base addresses of
// lane 0's slot for each directory state: a visit's pointers of lane 0 minus these bases are the plane
// offsets, the same for every slot of the uniform session layout.
struct ResidentCohortLanes {
    state::LaneView lanes;
    std::array<std::uintptr_t, kResidentLaneStates> base;
    // A taped group supplies the visit offset, which is the same in every slot.
    std::uintptr_t tape_base = 0U;
    std::size_t tape_group = 0U;
    const exec::CohortTableRow* table = nullptr;
    // A plain cohort descriptor has at most one query from each slot.
    bool independent_queries = false;
    attn::DecodeRequestShape attention_requests{};
    bool attention_full_window = false;

    // The tape plane of one stream of a visit: from the first group whose tape is bound; none when no group tapes.
    template <class Groups>
    [[nodiscard]] state::LanePlane tape_plane(const Groups& groups, unsigned stream) const {
        if (tape_base == 0U || groups[tape_group].state.tape[stream].empty()) return {state::kNoLanePlane, 0U};
        const auto at = reinterpret_cast<std::uintptr_t>(groups[tape_group].state.tape[stream].data());
        if (at < tape_base) throw std::logic_error("resident forward: lane tape outside its slot");
        return {kResidentLaneTape, static_cast<std::uint64_t>(at - tape_base)};
    }

    [[nodiscard]] state::LanePlane plane(std::uint32_t which, const void* address) const {
        const auto at = reinterpret_cast<std::uintptr_t>(address);
        if (which >= kResidentLaneStates || at < base[which]) throw std::logic_error("resident forward: lane plane outside its slot");
        return {which, static_cast<std::uint64_t>(at - base[which])};
    }
};

}  // namespace strix::serve
