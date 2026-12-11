#pragma once
#include <cstdint>

namespace strix::xport {

inline constexpr auto kTerminalRx = ~std::uint64_t{0};
inline constexpr unsigned kGatePollsPerRxProbe = 32;

// The poller supplies the device atomics and clock in HIP, or coherent words
// and a deterministic scheduler in the host test.
template<class Poll>
#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
bool wait_rx_lane(std::uint64_t sequence, bool has_gate, bool first_block, Poll& poll) {
    std::uint64_t seen = 0;
    if (!has_gate || first_block) {
        while ((seen = poll.load_rx()) < sequence) {
            if (poll.expired()) {
                poll.record_abort(sequence);
                seen = kTerminalRx;
                break;
            }
            poll.pause_rx();
        }
        if (poll.aborted()) seen = kTerminalRx;
        if (has_gate) poll.release_gate(seen == kTerminalRx ? kTerminalRx : sequence);
        return seen != kTerminalRx;
    }

    // Block zero normally opens the L2 gate, but block residency/order is
    // unspecified. A resident block must be able to consume the host release
    // (including terminal RX) even when no gate writer has run.
    unsigned before_probe = kGatePollsPerRxProbe;
    for (;;) {
        if (const auto gate = poll.load_gate(); gate >= sequence) return gate != kTerminalRx;
        const bool expired = poll.expired();
        if (--before_probe == 0 || expired) {
            if (const auto rx = poll.load_rx(); rx >= sequence) return rx != kTerminalRx && !poll.aborted();
            if (expired) {
                poll.record_abort(sequence);
                return false;
            }
            before_probe = kGatePollsPerRxProbe;
        }
        poll.pause_gate();
    }
}

}  // namespace strix::xport
