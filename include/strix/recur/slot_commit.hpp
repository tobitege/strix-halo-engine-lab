#pragma once

#include <cstdint>
#include <optional>

namespace strix {

struct GdnRowSpanControl {
    std::uint32_t pending_rows = 0;
    std::uint32_t pending_slot = 0;
};

namespace recur {

// The previous prefix was consumed by the forward. Only a nonempty keep
// publishes the other bank of retained projection operands for the next use.
[[nodiscard]]
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr GdnRowSpanControl commit_gdn_slot_prefix(GdnRowSpanControl previous,
                                                               std::uint32_t keep) noexcept {
    return {keep, previous.pending_slot ^ static_cast<std::uint32_t>(keep != 0U)};
}

// Round plan of the accepted-prefix control (STRIX_COHORT_GDN_REPLAY_PLAN). The previous keep decision is final when a
// verify round starts, so every GDN layer of the round reads the same slot and prefix length: the host snapshots the
// mapped word once per lane (nullopt = no plan, the device reads the mapped word per layer, as before).
[[nodiscard]] constexpr std::optional<GdnRowSpanControl> plan_gdn_round_control(
    bool enabled, const GdnRowSpanControl& mapped) noexcept {
    return enabled ? std::optional<GdnRowSpanControl>{mapped} : std::nullopt;
}

// What one segment of the fused prepare/recurrence launch is given: a planned snapshot (by value, no device read) or
// the mapped word. Both name the same control values; the commit launch always reads the mapped word.
struct GdnSegmentControl {
    const GdnRowSpanControl* mapped = nullptr;
    GdnRowSpanControl value{};
};
[[nodiscard]] constexpr GdnSegmentControl bind_gdn_segment_control(const GdnRowSpanControl* mapped,
                                                                  const GdnRowSpanControl* plan) noexcept {
    return plan ? GdnSegmentControl{nullptr, *plan} : GdnSegmentControl{mapped, {}};
}

}  // namespace recur
}  // namespace strix
