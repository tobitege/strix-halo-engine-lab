#pragma once

// Greedy acceptance of a speculative window as one device step (switch STRIX_SPEC_DEVICE_ACCEPT, default off,
// EXACT). The device compares the draft tokens with the target selections, writes the accepted count, the
// bonus selection and the next draft input into a small device ring that the next round reads, and posts
// the same slot to a pinned host mailbox. The host reads the mailbox lagged: it does not wait on an event
// per round. The body below is the one contract shared by the host reference and the device kernel; it
// equals spec::greedy_matching_prefix(drafts, target, stops) and keeps commit order and bits.

#include <cstdint>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strix/env_flags.hpp"

#include <span>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SPEC_ACCEPT_HD __host__ __device__
#else
#define STRIX_SPEC_ACCEPT_HD
#endif

namespace strix::spec {

// One accepted round. `round` is written last; a reader trusts the other fields only when `round` matches.
struct DeviceAcceptSlot {
    std::uint32_t accepted = 0;    // matching drafts kept before the pending selection
    std::uint32_t bonus = 0;       // target selection at row `accepted` (correction, stop or bonus)
    std::uint32_t next_input = 0;  // first input row of the next round (equals bonus for greedy)
    std::uint32_t round = 0;       // round sequence number, 1-based; 0 = empty
};

inline constexpr std::uint32_t kDeviceAcceptRing = 4U;

// drafts[0, count) against target[0, count]; target holds count + 1 selections (one per verified row).
STRIX_SPEC_ACCEPT_HD inline std::uint32_t device_accept_prefix(const std::uint32_t* drafts, std::uint32_t count,
                                                               const std::uint32_t* target,
                                                               const std::uint32_t* stops,
                                                               std::uint32_t stop_count) {
    std::uint32_t row = 0U;
    while (row < count && drafts[row] == target[row]) {
        for (std::uint32_t s = 0U; s < stop_count; ++s)
            if (target[row] == stops[s]) return row;
        ++row;
    }
    return row;
}

STRIX_SPEC_ACCEPT_HD inline DeviceAcceptSlot device_accept_round(const std::uint32_t* drafts, std::uint32_t count,
                                                                 const std::uint32_t* target,
                                                                 const std::uint32_t* stops,
                                                                 std::uint32_t stop_count, std::uint32_t round) {
    DeviceAcceptSlot slot;
    slot.accepted = device_accept_prefix(drafts, count, target, stops, stop_count);
    slot.bonus = target[slot.accepted];
    slot.next_input = slot.bonus;
    slot.round = round;
    return slot;
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
// Lagged host view of the pinned mailbox the device writes (one slot per lane). No event wait: the host
// polls `round` and reads the slot once it has been posted; a round not yet posted returns false.
class DeviceAcceptMailbox {
public:
    explicit DeviceAcceptMailbox(volatile DeviceAcceptSlot* pinned) : pinned_(pinned) {}
    bool poll(std::uint32_t lane, std::uint32_t round, DeviceAcceptSlot& out) const {
        volatile DeviceAcceptSlot& slot = pinned_[lane];
        if (slot.round != round) return false;
        out.accepted = slot.accepted;
        out.bonus = slot.bonus;
        out.next_input = slot.next_input;
        out.round = round;
        return slot.round == round;
    }

private:
    volatile DeviceAcceptSlot* pinned_;
};

inline bool device_accept_enabled() {
    static const bool on = envcfg::flag("STRIX_SPEC_DEVICE_ACCEPT", false, EnvFlagMatch::exact);
    return on;
}

// Host entry of the shared body; target holds drafts.size() + 1 selections.
inline std::uint32_t device_accept_count(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
                                         std::span<const std::uint32_t> stops) {
    const auto count = static_cast<std::uint32_t>(drafts.size() < target.size() ? drafts.size() : target.size());
    return device_accept_prefix(drafts.data(), count, target.data(), stops.data(),
                                static_cast<std::uint32_t>(stops.size()));
}
#endif

}  // namespace strix::spec
