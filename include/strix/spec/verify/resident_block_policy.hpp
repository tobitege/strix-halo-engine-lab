#pragma once

#include "strix/exec/draft_graph.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::spec {

// Use the same admission before loading the drafter and at the point where
// a CLI or a served lane submits its first scored window.
[[nodiscard]] inline bool resident_block_sampling_requested(const TokenSamplingPolicy& policy,
    const TokenSamplerOptions& options, bool sampled_tier) {
    return sampled_tier && token_sampling_enabled(policy) && exec::resident_draft_verify_requested(true) &&
        !options.trace_rng && options.force_reject_row == TokenSamplerOptions::forced_rejection_off &&
        device_draft_sampling_enabled(policy);
}

// Both explicit and automatically discovered block drafters can use resident verify.
[[nodiscard]] inline bool served_block_verify_enabled(bool bound_block) {
    return bound_block && exec::resident_draft_verify_requested(true) &&
        envcfg::flag("STRIX_SERVE_BLOCK_VERIFY", true, EnvFlagMatch::exact);
}

struct BlockRoutePolicy {
    bool resident = false;
    bool model_only = false;
    bool measured_cohort = false;
    bool legacy_named = false;

    bool operator==(const BlockRoutePolicy&) const = default;
};

// FAST and TURBO use the bound backend schedule for either source.
// Sampled windows use the shared resident admission above.
//
// measured_cohort: the backend binds the measured cohort route in FAST/TURBO (one route and pricing for a named and
// a discovered drafter). A backend that does not bind it keeps the incumbent named-only contract (the EXACT branch:
// the served block route and model-only drafting only for a named drafter) unless STRIX_SERVE_BLOCK_ROUTE names
// `chain` or `resident`, which selects the measured cohort route explicitly. The incumbent contract covers only the
// sources the incumbent had (a named file): an installed drafter (is_auto_drafter) has no incumbent route and takes
// the measured cohort route, so it never runs as a non-resident chain arm by default (CUDA zero-flag FAST C1: chain
// 68.9 tok/s decode vs resident 95.5, RTX receipts 12-04, same ids). Scheduling only: the ids do not depend on the
// route.
[[nodiscard]] inline BlockRoutePolicy resolve_block_route(const ResolvedDrafter& block, bool production_tier,
                                                           bool resident_by_default, bool measured_cohort = true) {
    if (!block.enabled()) return {};
    const auto incumbent = [&block]() -> BlockRoutePolicy {
        const bool named = block.source == DrafterSource::explicit_file;
        const bool resident = served_block_verify_enabled(named);
        return {resident, resident && named, false, named};
    };
    if (!production_tier) return incumbent();
    const auto* setting = envcfg::text("STRIX_SERVE_BLOCK_ROUTE");
    const std::string_view mode = setting ? setting : "";
    if (!mode.empty() && mode != "auto" && mode != "chain" && mode != "resident")
        throw std::invalid_argument("STRIX_SERVE_BLOCK_ROUTE requires auto, chain or resident");
    if (!measured_cohort && !is_auto_drafter(block.source) && (mode.empty() || mode == "auto")) return incumbent();
    const bool resident = served_block_verify_enabled(mode == "resident" || (mode != "chain" && resident_by_default));
    return {resident, resident, true, false};
}

// The startup receipt of the resolved route: which contract, and whether the engine binding or the switch chose it.
[[nodiscard]] inline std::string block_route_receipt(const BlockRoutePolicy& route, bool production_tier,
                                                     bool measured_cohort) {
    const bool env = envcfg::text("STRIX_SERVE_BLOCK_ROUTE") != nullptr;
    return std::string("strix-block-route/v1 production=") + (production_tier ? "1" : "0") +
           " engine_measured_cohort=" + (measured_cohort ? "1" : "0") +
           " measured_cohort=" + (route.measured_cohort ? "1" : "0") +
           " resident=" + (route.resident ? "1" : "0") + " model_only=" + (route.model_only ? "1" : "0") +
           " named=" + (route.legacy_named ? "1" : "0") + " source=" + (env ? "env" : "engine");
}

// The cohort scheduler admits adaptive depth for wide decode batches. A
// single resident lane keeps its incumbent width unless explicitly overridden.
[[nodiscard]] inline bool served_block_adaptive_width_enabled(bool automatic_default = true) {
    enum class Mode { automatic, off, on };
    static const auto mode = [] {
        constexpr auto name = "STRIX_SERVE_BLOCK_VERIFY_ADAPTIVE_WIDTH";
        const char* raw = envcfg::lookup_unrecorded(name);
        const bool on = envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
        const bool off = !envcfg::parse_flag(raw, true, EnvFlagMatch::exact);
        envcfg::record(name, raw, on ? "1" : off ? "0" : "auto");
        return on ? Mode::on : off ? Mode::off : Mode::automatic;
    }();
    return mode == Mode::on || (mode == Mode::automatic && automatic_default);
}

[[nodiscard]] inline bool served_block_screened_head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_HEAD", true, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline unsigned served_block_verify_rows(unsigned level, bool resident_window, bool served_block,
                                                       bool incumbent_upgrade) {
    if (!resident_window || (!served_block && !incumbent_upgrade)) return level;
    return std::max(level, served_block && served_block_screened_head_enabled() ? 2U : 1U);
}

[[nodiscard]] inline bool resident_block_pass_requested(const TokenSampler* sampler, bool sampled_tier,
                                                         bool served_block = false) {
    if (!sampler) return exec::resident_draft_verify_requested(served_block);
    return resident_block_sampling_requested(sampler->policy(), sampler->options(), sampled_tier);
}

}  // namespace strix::spec
