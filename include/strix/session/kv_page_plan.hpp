#pragma once

#include "strix/session/kv_capacity.hpp"

#include <cstdint>
#include <stdexcept>

namespace strix::session {

// Paged split of a visit cache plan (VisitCachePlan<Traits>, kv_row_append.hpp) for KvCapacity::reserve: the KV rows
// of every visit without a ring (full attention: one row per position) are paged by `page_tokens` positions; ring
// visits (sliding windows) and every convolution history stay in the slot's whole allocation. One rule for every
// engine: an engine passes its plan, never its own byte split. Host arithmetic only (no device readers are implied:
// a backend binds pages only where its attention walks a page directory).
struct KvPagePlan {
    KvPageLayout layout{};
    std::uint64_t paged_bytes_per_position = 0;  // full-attention K+V bytes of one position, all visits
    std::uint64_t ring_bytes = 0;                // ring-visit K+V bytes of one slot
    std::uint64_t convolution_bytes = 0;         // convolution histories of one slot
    // Bytes of one slot holding `positions` positions under the plan (whole part + its pages).
    [[nodiscard]] constexpr std::uint64_t slot_bytes(std::uint64_t positions) const noexcept {
        const auto pages = (positions + layout.page_tokens - 1U) / layout.page_tokens;
        return layout.whole_slot_bytes + pages * layout.page_bytes;
    }
};

template <class Plan>
[[nodiscard]] constexpr KvPagePlan kv_page_plan(const Plan& plan, std::uint64_t page_tokens) {
    if (page_tokens == 0U) throw std::invalid_argument("kv page plan: page_tokens is zero");
    constexpr std::uint64_t kPlaneBytes = 2U * 2U;  // K and V planes of 16-bit elements (Plan::kv_bytes)
    KvPagePlan out;
    for (const auto visit : Plan::visits()) {
        const auto& layout = plan.visit(visit);
        if (layout.kv.ring == 0U) out.paged_bytes_per_position += std::uint64_t{layout.kv.width} * kPlaneBytes;
        else out.ring_bytes += layout.kv_elements() * kPlaneBytes;
    }
    out.convolution_bytes = plan.convolution_bytes();
    out.layout.page_tokens = page_tokens;
    out.layout.page_bytes = out.paged_bytes_per_position * page_tokens;
    out.layout.whole_slot_bytes = out.ring_bytes + out.convolution_bytes;
    return out;
}

}  // namespace strix::session
