#pragma once

#include "strix/env_flags.hpp"

#include <array>
#include <cstdint>

namespace strix::spec {

inline constexpr char mtp_resident_window_env[] = "STRIX_MTP_RESIDENT_WINDOW";

[[nodiscard]] inline bool mtp_resident_window_enabled() {
    static const bool enabled = envcfg::flag(mtp_resident_window_env, false, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr char mtp_window_graph_env[] = "STRIX_MTP_WINDOW_GRAPH";

[[nodiscard]] inline bool mtp_window_graph_enabled() {
    static const bool enabled = envcfg::flag(mtp_window_graph_env, false, EnvFlagMatch::exact);
    return enabled;
}

struct MtpResidentWindowLimits {
    std::uint32_t drafts = 0;
    std::uint32_t budget = 0;
    std::uint64_t position = 0;
    std::uint64_t capacity = 0;
    bool history_available = false;
};

// Only full, admitted owners. Tails and missing owners keep the eager verifier.
[[nodiscard]] constexpr bool mtp_resident_window_fits(
    std::uint32_t rows, const MtpResidentWindowLimits& limits) noexcept {
    return (rows == 2U || rows == 4U || rows == 8U) && limits.history_available &&
        limits.position < limits.capacity && rows <= limits.capacity - limits.position &&
        rows <= limits.budget && rows - 1U <= limits.drafts;
}

// Values that advance every round. They never belong to the replay key.
// pending is the row-0 input token; continuation_epoch names the device
// continuation packet generation the window was seeded from.
struct MtpWindowFrontier {
    std::uint64_t position = 0;
    std::uint32_t pending = 0;
    std::uint64_t continuation_epoch = 0;
    friend bool operator==(const MtpWindowFrontier&, const MtpWindowFrontier&) = default;
};

// How the captured launchers consume the frontier.
// host_scalars: kernels take the frontier as scalar arguments, so a program
// replays only at the frontier it was captured at.
// continuation_packet: every launcher reads the frontier from the shared
// device MtpContinuationPacket (spec/verify/device_window_accept.hpp), whose
// address and allocation generation the key holds; its epoch is checked on
// the device (mtp_continuation_matches). A program then replays across
// advancing frontiers without recapture.
enum class MtpWindowFrontierSource : std::uint32_t { host_scalars, continuation_packet };

// Only what a captured program depends on: shape, model and kernel plan,
// allocations and the frontier source. Advancing scalars live in
// MtpWindowFrontier.
struct MtpWindowGraphKey {
    std::uint32_t rows = 0;
    std::uint32_t vocabulary_rows = 0;
    std::uint64_t capacity = 0;
    std::uint64_t execution = 0;
    std::uint64_t kernel_plan = 0;
    std::uint64_t allocation_generation = 0;
    std::array<std::uintptr_t, 5> bindings{};
    MtpWindowFrontierSource frontier_source = MtpWindowFrontierSource::host_scalars;
    std::uintptr_t frontier_packet = 0;
    std::uint64_t frontier_packet_generation = 0;
    friend bool operator==(const MtpWindowGraphKey&, const MtpWindowGraphKey&) = default;
};

// A host-scalar key names no packet; a packet key names a live, aligned one.
[[nodiscard]] constexpr bool mtp_window_graph_key_valid(const MtpWindowGraphKey& key) noexcept {
    if (key.frontier_source == MtpWindowFrontierSource::host_scalars)
        return key.frontier_packet == 0U && key.frontier_packet_generation == 0U;
    return key.frontier_source == MtpWindowFrontierSource::continuation_packet &&
        key.frontier_packet != 0U && key.frontier_packet % alignof(std::uint64_t) == 0U &&
        key.frontier_packet_generation != 0U;
}

// The rows written from the frontier stay inside the captured capacity.
[[nodiscard]] constexpr bool mtp_window_frontier_fits(
    const MtpWindowGraphKey& key, const MtpWindowFrontier& frontier) noexcept {
    return frontier.position < key.capacity && key.rows <= key.capacity - frontier.position;
}

struct MtpWindowGraphInstall {
    MtpWindowGraphKey key;
    MtpWindowFrontier frontier;
};

enum class MtpWindowGraphAction { eager, capture, replay };

// One executable per owner: a different key never replays and never
// recaptures. Host-scalar programs replay only at their captured frontier;
// packet programs replay at any frontier that fits.
[[nodiscard]] constexpr MtpWindowGraphAction mtp_window_graph_action(bool admitted,
    const MtpWindowGraphInstall* installed, const MtpWindowGraphKey& key,
    const MtpWindowFrontier& frontier) noexcept {
    if (!admitted || !mtp_window_graph_key_valid(key)) return MtpWindowGraphAction::eager;
    const bool packet = key.frontier_source == MtpWindowFrontierSource::continuation_packet;
    if (packet && !mtp_window_frontier_fits(key, frontier)) return MtpWindowGraphAction::eager;
    if (!installed) return MtpWindowGraphAction::capture;
    if (!(installed->key == key)) return MtpWindowGraphAction::eager;
    return packet || installed->frontier == frontier ? MtpWindowGraphAction::replay : MtpWindowGraphAction::eager;
}

} // namespace strix::spec
