#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>

namespace strix::spec {

struct RoundLaneReceipt {
    std::uint32_t slot;
    std::uint64_t generation, position;
    std::uint32_t offered, verified, accepted, emitted;
};

// On a chained round these non-overlapping intervals are measured on the
// producer stream. Draft includes a successor when the graph prepares one.
struct RoundDeviceTimes {
    double draft_ms, verify_ms, accept_repair_ms;
    std::optional<double> draft_foreground_ms = {}, draft_successor_ms = {};
};

// Three consecutive device intervals of one round (verify, accept and reply,
// draft). An unfinished or reordered event gives no split.
[[nodiscard]] inline std::optional<RoundDeviceTimes> round_device_times(std::optional<double> verify,
                                                                        std::optional<double> accept,
                                                                        std::optional<double> draft) noexcept {
    if (!verify || !accept || !draft || *verify < 0.0 || *accept < 0.0 || *draft < 0.0) return std::nullopt;
    return RoundDeviceTimes{*draft, *verify, *accept};
}

struct RoundReceipt {
    std::uint64_t step = 0;
    std::string_view route;
    std::span<const RoundLaneReceipt> lanes;
    std::uint32_t passes = 0, physical_rows = 0, pass_rows = 0;
    // Host interval measurements on ordinary routes. A timed chained route
    // uses producer intervals plus foreground planning and publication.
    std::optional<double> draft_ms, verify_ms, accept_repair_ms, host_ms;
    double total_ms = 0.0;
    bool prompt = false;
    bool captured = false;
    std::uint32_t readbacks = 0;  // 0: the route did not report a count
    std::uint32_t draft_lanes = 0, replays = 0;
    std::optional<RoundDeviceTimes> device;
};

[[nodiscard]] inline bool round_receipt_enabled() noexcept {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPEC_ROUND_RECEIPT", false, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline std::string format_round_receipt(const RoundReceipt& round) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(6);
    out << "strix-spec-round/v1 {\"step\":" << round.step << ",\"route\":\"" << round.route
        << "\",\"prompt\":" << (round.prompt ? "true" : "false") << ",\"passes\":" << round.passes
        << ",\"physical_rows\":" << round.physical_rows << ",\"pass_rows\":" << round.pass_rows
        << ",\"captured\":" << (round.captured ? "true" : "false") << ",\"replays\":" << round.replays
        << ",\"draft_lanes\":" << round.draft_lanes << ",\"readbacks\":";
    if (round.readbacks != 0U) out << round.readbacks;
    else out << "null";
    out << ",\"total_ms\":" << round.total_ms;
    const auto phase = [&](std::string_view name, std::optional<double> ms) {
        out << ",\"" << name << "\":";
        if (ms) out << *ms;
        else out << "null";
    };
    phase("draft_ms", round.draft_ms);
    phase("verify_ms", round.verify_ms);
    phase("accept_repair_ms", round.accept_repair_ms);
    phase("host_ms", round.host_ms);
    if (round.device) {
        out << ",\"device\":{\"draft_ms\":" << round.device->draft_ms
            << ",\"verify_ms\":" << round.device->verify_ms
            << ",\"accept_repair_ms\":" << round.device->accept_repair_ms;
        if (round.device->draft_foreground_ms) phase("draft_foreground_ms", round.device->draft_foreground_ms);
        if (round.device->draft_successor_ms) phase("draft_successor_ms", round.device->draft_successor_ms);
        out << '}';
    }
    out << ",\"lanes\":[";
    const char* between = "";
    for (const auto& lane : round.lanes) {
        out << between << "{\"slot\":" << lane.slot << ",\"generation\":" << lane.generation
            << ",\"position\":" << lane.position << ",\"offered\":" << lane.offered
            << ",\"verified\":" << lane.verified << ",\"accepted\":" << lane.accepted
            << ",\"emitted\":" << lane.emitted << '}';
        between = ",";
    }
    out << "]}";
    return out.str();
}

inline void write_round_receipt(const RoundReceipt& round) {
    std::fprintf(stderr, "%s\n", format_round_receipt(round).c_str());
}

}  // namespace strix::spec
