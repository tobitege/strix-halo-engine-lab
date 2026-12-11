#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/state/lane_view.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAGED_LANES_HD __host__ __device__
#else
#define STRIX_PAGED_LANES_HD
#endif

namespace strix::attn {

// Resolve the visit's table and position using the resident step's device
// columns. Only physical layout offsets are fixed at graph capture time.
struct PagedStepLanes {
    state::LaneView view;
    state::LanePlane table;
    kv_grouped_rows::Pages geometry;
    unsigned first_row, count;

    [[nodiscard]] STRIX_PAGED_LANES_HD bool writes(unsigned index) const {
        return state::lane_writes(view, first_row + index);
    }

    [[nodiscard]] STRIX_PAGED_LANES_HD kv_grouped_rows::Lane operator[](unsigned index) const {
        const auto lane = first_row + index;
        auto pages = geometry;
        pages.blocks = state::lane_plane<const std::uintptr_t>(view, table, lane);
        pages.affine = {};  // the affine shortcut belongs to one host snapshot
        return {pages, state::lane_position(view, lane)};
    }
};

}  // namespace strix::attn

#undef STRIX_PAGED_LANES_HD
