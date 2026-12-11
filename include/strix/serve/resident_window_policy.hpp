#pragma once

#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace strix::serve {

// Keep HIP opt-in until its served window shapes have an identity and speed receipt.
[[nodiscard]] inline bool resident_window_programs_requested(const char* setting, bool hip) {
    return envcfg::flag(setting, !hip, EnvFlagMatch::exact);
}

// The cache is private to the decoder and its loaded weight images. KV
// placement and the visit range describe the device operands of a window.
// Width and the physical tape, history and head bindings are keyed separately.
struct ResidentWindowGeometry {
    kv::Form kv_form;
    unsigned page_rows;
    unsigned visit_first;
    unsigned visit_last;
    std::uint64_t launch_epoch;
    bool operator==(const ResidentWindowGeometry&) const = default;
};

// A served drafted chain (one slot, 1+K rows) verifies through the slot window programs. CUDA declined them
// whenever fixed cohort step programs exist on a multi-slot decoder; the window-program budget now protects the
// slots, so this switch (default OFF until the gate v2 identity ticket) admits them beside the cohort programs.
[[nodiscard]] inline bool chain_windows_beside_cohort_requested() {
    return envcfg::flag("STRIX_SERVE_CHAIN_WINDOWS", false, EnvFlagMatch::exact);
}

// The first term that declines resident verify window programs, in evaluation order. The receipt names it.
enum class ResidentWindowDecline : std::uint8_t {
    none, cohort_preferred, off, step_graphs, unstable, kv_form, verify_rows, paged, integer_projection, tape,
};

[[nodiscard]] constexpr const char* resident_window_decline_name(ResidentWindowDecline reason) noexcept {
    switch (reason) {
    case ResidentWindowDecline::none: return "none";
    case ResidentWindowDecline::cohort_preferred: return "cohort_preferred";
    case ResidentWindowDecline::off: return "off";
    case ResidentWindowDecline::step_graphs: return "step_graphs";
    case ResidentWindowDecline::unstable: return "unstable";
    case ResidentWindowDecline::kv_form: return "kv_form";
    case ResidentWindowDecline::verify_rows: return "verify_rows";
    case ResidentWindowDecline::paged: return "paged";
    case ResidentWindowDecline::integer_projection: return "integer_projection";
    case ResidentWindowDecline::tape: return "tape";
    }
    return "unknown";
}

struct ResidentWindowAdmission {
    bool hip = false;
    bool requested = false;            // owner A/B setting (set_window_programs)
    bool slot_windows = false;         // HIP served windows beside the independent cohort cache
    bool chain_beside_cohort = false;  // CUDA: chain_windows_beside_cohort_requested()
    unsigned slots = 0U;
    bool cohort_step_graphs = false;
    bool cohort_enabled = false;
    bool step_graphs = false;
    bool stable = false;               // host taps off and stable weights
    bool kv_windows = false;
    bool verify_rows = false;          // HIP: served verify rows bound
    bool paged = false;
    bool integer_projection = false;
    unsigned tape_rows = 0U;
};

// Backend-neutral admission of resident verify window programs (both backends bind it). Switch OFF: the
// incumbent predicate term for term.
[[nodiscard]] constexpr ResidentWindowDecline resident_window_admission(const ResidentWindowAdmission& in) noexcept {
    using enum ResidentWindowDecline;
    const bool beside = in.hip ? in.slot_windows : in.chain_beside_cohort;
    if (!beside && in.slots > 1U && in.cohort_step_graphs && in.cohort_enabled) return cohort_preferred;
    if (!in.requested) return off;
    if (!in.step_graphs) return step_graphs;
    if (!in.stable) return unstable;
    if (!in.kv_windows) return kv_form;
    if (in.hip) {
        if (!in.verify_rows) return verify_rows;
        return in.slot_windows || in.tape_rows > 1U ? none : tape;
    }
    // The CUDA taped program is qualified on device-resident linear BF16 KV.
    if (in.paged) return paged;
    if (in.integer_projection) return integer_projection;
    return in.tape_rows > 1U ? none : tape;
}

// Startup receipt of the served chain verify programs (requested switch, captured programs, first declining term).
[[nodiscard]] inline std::string chain_windows_receipt(bool requested, bool effective, const char* decline) {
    std::string line = "strix-chain-windows/v1 requested=";
    line += requested ? '1' : '0';
    line += " effective=";
    line += effective ? '1' : '0';
    line += " reason=";
    line += effective ? "none" : decline && *decline ? decline : "off";
    return line;
}

[[nodiscard]] constexpr unsigned resident_taped_window_limit(unsigned verify_rows, unsigned tape_rows,
                                                               unsigned context, unsigned lane_rows) noexcept {
    return std::min({verify_rows, tape_rows, context, lane_rows});
}

}  // namespace strix::serve
