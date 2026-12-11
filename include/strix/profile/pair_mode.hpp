#pragma once

// --pair-mode for every launcher. strix-serve and strix run|serve resolve the option here, so one request gives one
// outcome whichever entry point starts the worker: forwarded to an engine that reads it, resolved from the model's
// [multi_device] declaration otherwise, or refused by name.

#include "strix/engine_profile.hpp"
#include "strix/model_description.hpp"
#include "strix/pair/mode.hpp"
#include "strix/profile/multi_device.hpp"
#include "strix/serve/json.hpp"

#include <optional>
#include <string_view>

namespace strix::profile {

// Families whose engine reads --pair-mode and resolves it on its own memory ledger: the option is forwarded
// (pair::mode_argument) and nothing else about their launch changes.
[[nodiscard]] bool engine_reads_pair_mode(std::string_view family) noexcept;

struct PairModeFamily {
    std::string_view family;   // registry family key
    std::string_view model;    // registry model name, for the refusal text
};

// --pair-mode for a family whose engine does not read it.
//   replica (and auto, which has no other candidate without an engine ledger): the model must declare and resolve
//     the replica form for two devices. The worker then starts as the ordinary whole-model server it is and
//     strix-router holds the pair, so nothing is added to the launch; the result is the receipt
//     (schema strix-pair-mode/v1, `resolved_by` = the launcher).
//   split, disaggregate: the model's declared two-device form is written into `placement` (form, at least two
//     devices) and the planner's admission decides: inspection prints the plan, a launch runs only a form an engine
//     executes. No receipt: the placement query carries the mode.
// `placement` is the launch's own query (asset, ready requests, prompt rows), so the split form chosen here is the
// one the final query selects for the same pair. std::invalid_argument names the mode, the family and the model for
// a form the model does not declare or cannot resolve.
[[nodiscard]] std::optional<serve::Json> resolve_launcher_pair_mode(pair::StartupMode requested,
    const PairModeFamily& model, const model_description::ModelDescription& description, std::optional<Name> tier,
    multi_device::Query& placement, std::string_view resolved_by);

} // namespace strix::profile
