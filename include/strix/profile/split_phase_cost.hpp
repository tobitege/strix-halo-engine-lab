#pragma once

#include "strix/pair/planner.hpp"
#include "strix/profile/multi_device.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::profile::multi_device {

// All ranks must agree before one enters a collective prefill route. Scope
// the calibration to the requested route and include its bytes in the vote.
[[nodiscard]] inline std::uint64_t phase_route_fingerprint(std::string_view route, std::string_view calibration) {
    return placement_reference_hash(std::string(route) + '\n' + std::string(calibration));
}

struct PhaseShape {
    std::uint32_t prompt_rows = 0, context = 0, window_rows = 0, output_tokens = 0;
    std::string incumbent;
    bool operator==(const PhaseShape&) const = default;
};

// Calibration for one fixed workload and one deployment. Prefill stages
// includes seam traffic. Setup includes local staging, teacher replay and
// the prompt tail. Decode prices use milliseconds per emitted token.
struct PhaseMeasurements {
    PhaseShape shape;
    double single_prefill_ms = 0., incumbent_prefill_ms = 0., stages_ms = 0., setup_ms = 0.;
    double single_decode_ms = 0., tensor_decode_ms = 0.;
    double host_trip_us = 0., host_gbytes_ps = 0.;
    // Free headroom after both whole-model decode replicas. Cost includes
    // temporary state, prompt arenas, staging and the link's queued buffers.
    std::array<std::uint64_t, 2> free_bytes{}, extra_bytes{};
};

[[nodiscard]] inline PhaseMeasurements parse_phase_measurements(std::string_view text) {
    std::istringstream in{std::string(text)};
    const auto word = [&] {
        std::string s;
        if (!(in >> s)) throw std::invalid_argument("split phase measurement: missing field");
        return s;
    };
    const auto read = [&]<class T>(T& value) {
        const auto s = word();
        const auto end = s.data() + s.size();
        const auto [last, ec] = std::from_chars(s.data(), end, value);
        if (ec != std::errc{} || last != end)
            throw std::invalid_argument("split phase measurement: invalid numeric field " + s);
    };
    if (word() != "strix-split-phase-v1") throw std::invalid_argument("split phase measurement: unknown version");
    PhaseMeasurements out;
    read(out.shape.prompt_rows);
    read(out.shape.context);
    read(out.shape.window_rows);
    read(out.shape.output_tokens);
    out.shape.incumbent = word();
    read(out.single_prefill_ms);
    read(out.incumbent_prefill_ms);
    read(out.stages_ms);
    read(out.setup_ms);
    read(out.single_decode_ms);
    read(out.tensor_decode_ms);
    read(out.host_trip_us);
    read(out.host_gbytes_ps);
    for (auto& bytes : out.free_bytes) read(bytes);
    for (auto& bytes : out.extra_bytes) read(bytes);
    std::string extra;
    if (in >> extra) throw std::invalid_argument("split phase measurement: extra field " + extra);
    return out;
}

// Each layer is sent once to the other rank. Opposite directions serialize.
// This is the v1 relayout framing (two headers, two votes, two final counts,
// then one frame plus one payload per layer). Teacher rows and boundary logits
// are separate trailing messages. `stages_ms` already includes the start vote.
struct RelayoutCost {
    std::uint64_t state_bytes = 0, teacher_bytes = 0, logits_bytes = 0, framing_bytes = 0, largest_layer = 0;
    std::uint64_t wire_bytes = 0;
    std::uint32_t trips = 0;
};

[[nodiscard]] inline RelayoutCost replicated_relayout_cost(std::span<const std::uint64_t> layers,
                                                           std::uint64_t teacher, std::uint64_t logits) {
    RelayoutCost out;
    const auto accumulate = [](std::uint64_t& total, std::uint64_t bytes) {
        if (bytes > std::numeric_limits<std::uint64_t>::max() - total)
            throw std::invalid_argument("split phase measurement: handoff bytes overflow");
        total += bytes;
    };
    if (layers.size() > (std::numeric_limits<std::uint32_t>::max() - 8U) / 2U)
        throw std::invalid_argument("split phase measurement: handoff trips overflow");
    out.framing_bytes = 2U * (7U + 1U + 1U) * sizeof(std::uint64_t);
    out.trips = 6U;
    for (const auto bytes : layers) {
        if (bytes == 0U) continue;
        accumulate(out.state_bytes, bytes);
        out.framing_bytes += 2U * sizeof(std::uint64_t);
        out.trips += 2U;
        out.largest_layer = std::max(out.largest_layer, bytes);
    }
    out.teacher_bytes = teacher;
    out.logits_bytes = logits;
    out.trips += static_cast<std::uint32_t>(teacher != 0U) + static_cast<std::uint32_t>(logits != 0U);
    out.wire_bytes = out.state_bytes;
    accumulate(out.wire_bytes, teacher);
    accumulate(out.wire_bytes, logits);
    accumulate(out.wire_bytes, out.framing_bytes);
    return out;
}

[[nodiscard]] inline pair::planner::SplitPhaseDecision measured_layer_tensor(
    const PhaseMeasurements& measured, const PhaseShape& shape, const RelayoutCost& handoff,
    const std::vector<double>& rank_read_rates_gbytes_ps, bool exact) {
    namespace planner = pair::planner;
    const auto refuse = [](std::string reason) {
        planner::SplitPhaseDecision result;
        result.reason = std::move(reason);
        result.line = "split_phase_refused: placement=stages reason=\"" + result.reason + "\"";
        return result;
    };
    if (measured.shape != shape || shape.prompt_rows == 0U || shape.window_rows == 0U ||
        shape.context < shape.prompt_rows || shape.output_tokens < 2U)
        return refuse("measurements do not match prompt, context, width, output or incumbent route");
    const auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
    if (!positive(measured.single_prefill_ms) || !positive(measured.incumbent_prefill_ms) ||
        !positive(measured.stages_ms) || !positive(measured.single_decode_ms) || !positive(measured.tensor_decode_ms) ||
        !positive(measured.host_trip_us) || !positive(measured.host_gbytes_ps))
        return refuse("needs positive finite phase durations and host link measurements");
    // The local scratch peaks are supplied by the executor's calibration.
    // Each rank must at least fit the largest layer frame during the relayout.
    if (measured.extra_bytes[0] < handoff.largest_layer || measured.extra_bytes[1] < handoff.largest_layer)
        return refuse("incremental residency omits the layer staging buffer");
    if (rank_read_rates_gbytes_ps.size() != 2U) return refuse("needs two whole-model ranks");
    auto rates = rank_read_rates_gbytes_ps;
    for (auto& rate : rates) rate *= 1e6;
    if (!std::ranges::all_of(rates, positive)) return refuse("needs two positive finite rank read rates");
    auto devices = device::rank_set(rates, device::FactSource::observed, "host");
    const dist::LinkCost host{measured.host_trip_us, 1.0e-3 / measured.host_gbytes_ps, 0.0};
    if (!host.valid()) return refuse("host link measurement outside representable range");
    device::set_measured(devices, 0U, 1U, device::GapClass::idle, host);
    planner::Costs costs;
    costs.set = &devices;
    const auto plan = [&](planner::Form form, planner::Regime regime, double single, double paired) {
        planner::Plan out;
        out.regime = regime;
        out.rows = shape.window_rows;
        out.windows = 1U + (shape.prompt_rows - 1U) / shape.window_rows;
        out.single_ms = single;
        out.device_hash = device::digest(devices);
        out.all.resize(static_cast<std::size_t>(planner::Form::tensor) + 1U);
        auto& candidate = out.all[static_cast<std::size_t>(form)];
        candidate.form = form;
        candidate.admissible = true;
        candidate.units = {0U, 1U};
        candidate.ms = paired;
        candidate.trips = 0U;  // already included in the observed phase durations
        return out;
    };
    const auto prefill = plan(planner::Form::layers, planner::Regime::prefill, measured.single_prefill_ms, measured.stages_ms);
    const auto decode = plan(planner::Form::tensor, planner::Regime::decode_plain, measured.single_decode_ms, measured.tensor_decode_ms);
    planner::SplitPhaseOption option;
    option.name = "stages";
    option.extra_resident_bytes.assign(measured.extra_bytes.begin(), measured.extra_bytes.end());
    option.handoff_fixed_bytes = handoff.wire_bytes;
    option.handoff_trips = handoff.trips;
    option.handoff_setup_ms = measured.setup_ms;
    option.handoff_exact = exact;
    auto decision = planner::split_phase(costs, {option.name, shape.prompt_rows, shape.context, 1U,
                                          {measured.free_bytes.begin(), measured.free_bytes.end()}}, option, prefill, decode);
    if (decision.admissible && !planner::DeviceGain{measured.incumbent_prefill_ms, decision.prefill_with_handoff_ms, 0.0}.clears())
        return refuse("prefill plus handoff does not beat the incumbent prefill");
    decision.line += " state_bytes=" + std::to_string(handoff.state_bytes) + " teacher_bytes=" + std::to_string(handoff.teacher_bytes) +
                     " logits_bytes=" + std::to_string(handoff.logits_bytes) + " framing_bytes=" + std::to_string(handoff.framing_bytes) +
                     " incumbent=" + shape.incumbent + " incumbent_prefill_ms=" + std::to_string(measured.incumbent_prefill_ms) +
                     " decode_units=ms_per_emitted_token";
    return decision;
}

} // namespace strix::profile::multi_device
