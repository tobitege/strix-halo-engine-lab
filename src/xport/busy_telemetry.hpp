#pragma once
// In-band producer-busy telemetry of a pair channel (zero-migration load balance, any engine).
//
// Each rank measures how long its GPU needed to produce every message of a step and both ranks learn both numbers
// without one extra frame:
//
//   measure  the progress thread already timestamps, per message, when it saw the producer's TX flag and when it
//            released the RX flag. Inside one step the time from the release of message k to the TX flag of message
//            k + 1 is the device time of that rank between two joins (consumer k, the layer work, producer k + 1). Their
//            sum over a step is the rank's busy time. It is taken with the host clock: the device clock of the
//            supported GPUs is a 20-bit cycle register and cannot time a step.
//   carry    a frame whose trailer carries no inline payload CRC (a deferred CRC, or CRC off) has an unused crc32c
//            word. With the telemetry on, such a frame sets kBusy in the trailer flags and stores the busy time of the
//            last completed step there, in microseconds. A frame with an inline CRC is never changed. Both ranks apply
//            the same rule to the same frame, so the trailer identity check also checks that both have it on.
//   agree    for a carrying frame each rank holds the pair (rank 0's value, rank 1's value): its own stamp and the
//            peer's trailer. The first carrying frame of every step is one sample of BusyShare, an integer filter, so
//            both ranks compute the same share bit for bit and can move work by it with no exchange of their own.
//
// Off by default (the trailer bytes of every engine are unchanged); <ENV>BUSY=1 on both ranks turns it on.
#include <cstdint>

namespace strix::xport {

// Trailer flag of a frame that carries a busy time in its crc32c word. Above every engine's CRC flags, below the
// split-frame flag.
inline constexpr std::uint16_t kTrailerBusy = 0x4000;

// The frame's crc32c word is free: its payload CRC is deferred to the next trailer, or there is none.
[[nodiscard]] constexpr bool trailer_carries_busy(bool enabled, bool crc, bool deferred) noexcept {
    return enabled && (!crc || deferred);
}
template<class Trailer>
constexpr void stamp_busy(Trailer& trailer, std::uint32_t busy_us) noexcept {
    trailer.flags = static_cast<decltype(trailer.flags)>(trailer.flags | kTrailerBusy);
    trailer.crc32c = busy_us;
}
template<class Trailer>
[[nodiscard]] constexpr bool has_busy(const Trailer& trailer) noexcept { return (trailer.flags & kTrailerBusy) != 0; }

// Progress thread: the busy time of each step from the two timestamps it already takes (nanoseconds, any monotonic
// origin). A step is the run of consecutive device-produced messages with one tag step.
class BusyMeter {
public:
    // The TX flag of a message of `step` was seen at `ns`.
    constexpr void producer_seen(std::uint64_t step, std::uint64_t ns) noexcept {
        if (!open_ || step != step_) {
            if (open_ && gaps_ != 0) last_us_ = saturate_us(busy_ns_);  // a one-message step has no interval to report
            open_ = true;
            step_ = step;
            busy_ns_ = 0;
            gaps_ = 0;
            released_ = false;
            return;
        }
        if (released_ && ns >= released_ns_) {
            busy_ns_ += ns - released_ns_;
            ++gaps_;
        }
        released_ = false;
    }
    // The RX flag of that message was released at `ns`: its consumer may run.
    constexpr void consumer_released(std::uint64_t ns) noexcept {
        released_ns_ = ns;
        released_ = true;
    }
    // Busy time of the last completed step (0 until one completed).
    [[nodiscard]] constexpr std::uint32_t last_us() const noexcept { return last_us_; }

private:
    [[nodiscard]] static constexpr std::uint32_t saturate_us(std::uint64_t ns) noexcept {
        const std::uint64_t us = (ns + 500U) / 1000U;
        return us > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<std::uint32_t>(us);
    }
    std::uint64_t step_ = 0, busy_ns_ = 0, released_ns_ = 0;
    std::uint32_t gaps_ = 0, last_us_ = 0;
    bool open_ = false, released_ = false;
};

// The peer-agreed speed share. Integer arithmetic only: both ranks feed the same pairs in the same order and hold the
// same state. Every kWindow samples the window means enter an exponential average (weight 1/8, Q16.16 microseconds);
// the share of rank 0 is its speed over the pair's, busy1 / (busy0 + busy1), kept inside [kMinShare, kMaxShare].
class BusyShare {
public:
    static constexpr unsigned kWindow = 64;
    static constexpr std::uint32_t kOne = 1U << 16U;         // Q16.16
    static constexpr std::uint32_t kHalf = kOne / 2U;
    static constexpr std::uint32_t kMinShare = 22938U;       // 0.35
    static constexpr std::uint32_t kMaxShare = 42598U;       // 0.65

    constexpr void sample(std::uint32_t rank0_us, std::uint32_t rank1_us) noexcept {
        window_[0] += rank0_us;
        window_[1] += rank1_us;
        ++samples_;
        if (++count_ != kWindow) return;
        for (unsigned r = 0; r < 2U; ++r) {
            const auto mean = static_cast<std::int64_t>((window_[r] << 16U) / kWindow);
            average_[r] = updates_ == 0 ? mean : average_[r] + (mean - average_[r]) / 8;
            window_[r] = 0;
        }
        count_ = 0;
        ++updates_;
    }
    // Rank 0's share of the pair's speed in Q16.16; one half until the first window closed or with no signal.
    [[nodiscard]] constexpr std::uint32_t rank0_share() const noexcept {
        const std::uint64_t b0 = static_cast<std::uint64_t>(average_[0]), b1 = static_cast<std::uint64_t>(average_[1]);
        if (updates_ == 0 || b0 + b1 == 0) return kHalf;
        const std::uint64_t share = (b1 << 16U) / (b0 + b1);
        return share < kMinShare ? kMinShare : share > kMaxShare ? kMaxShare : static_cast<std::uint32_t>(share);
    }
    [[nodiscard]] constexpr std::uint32_t share(unsigned rank) const noexcept {
        return rank == 0 ? rank0_share() : kOne - rank0_share();
    }
    // Rows of `rows` that rank 0 takes at this share, rounded to nearest.
    [[nodiscard]] constexpr std::uint64_t rank0_rows(std::uint64_t rows) const noexcept {
        return (rows * rank0_share() + kHalf) >> 16U;
    }
    [[nodiscard]] constexpr std::uint64_t samples() const noexcept { return samples_; }
    [[nodiscard]] constexpr std::uint64_t updates() const noexcept { return updates_; }
    [[nodiscard]] constexpr std::uint64_t average_us_q16(unsigned rank) const noexcept {
        return static_cast<std::uint64_t>(average_[rank & 1U]);
    }
    [[nodiscard]] constexpr bool operator==(const BusyShare&) const noexcept = default;

private:
    std::uint64_t window_[2]{};
    std::int64_t average_[2]{};  // Q16.16 microseconds, never negative
    std::uint64_t samples_ = 0, updates_ = 0;
    unsigned count_ = 0;
};

// What a channel reports (read after drain(), like its Stats).
struct BusyTelemetry {
    bool enabled = false;
    std::uint64_t frames = 0;       // frames that carried a busy time
    std::uint32_t local_us = 0;     // the last value this rank stamped
    std::uint32_t peer_us = 0;      // the last value the peer stamped
    BusyShare share;
};

// The progress thread's side of the telemetry, in the order it handles one message: producer_seen() when the TX flag
// is seen, stamp() on the outgoing trailer, received() once the peer's trailer passed the identity check (the flags
// are then equal, so the peer's frame carries its value exactly when ours does), consumer_released() after the RX flag.
// Seals and host-direct frames are not passed in: they are not device-produced messages.
class BusyLink {
public:
    constexpr explicit BusyLink(bool enabled = false) noexcept { state_.enabled = enabled; }
    constexpr void producer_seen(std::uint64_t step, std::uint64_t ns) noexcept {
        if (state_.enabled) meter_.producer_seen(step, ns);
    }
    // Stamps `trailer` when its crc32c word is free; returns whether it carries.
    template<class Trailer>
    constexpr bool stamp(Trailer& trailer, bool crc, bool deferred) noexcept {
        if (!trailer_carries_busy(state_.enabled, crc, deferred)) return false;
        stamp_busy(trailer, meter_.last_us());
        return true;
    }
    template<class Trailer>
    constexpr void received(const Trailer& own, const Trailer& peer, unsigned rank, std::uint64_t step) noexcept {
        if (!has_busy(own) || !has_busy(peer)) return;
        state_.frames += 1;
        state_.local_us = own.crc32c;
        state_.peer_us = peer.crc32c;
        if (sampled_ && step == step_) return;  // one sample per step: its first carrying frame, the same on both ranks
        state_.share.sample(rank == 0 ? own.crc32c : peer.crc32c, rank == 0 ? peer.crc32c : own.crc32c);
        step_ = step;
        sampled_ = true;
    }
    constexpr void consumer_released(std::uint64_t ns) noexcept {
        if (state_.enabled) meter_.consumer_released(ns);
    }
    [[nodiscard]] constexpr const BusyTelemetry& telemetry() const noexcept { return state_; }

private:
    BusyMeter meter_;
    BusyTelemetry state_;
    std::uint64_t step_ = 0;
    bool sampled_ = false;
};

}  // namespace strix::xport
