#pragma once

#include "strix/deploy/binding.hpp"
#include "strix/pair/control_channel.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::pair {

enum class StartupMode { automatic, replica, split, disaggregate };

inline constexpr std::string_view mode_option = "--pair-mode";

[[nodiscard]] constexpr std::string_view mode_name(StartupMode mode) noexcept {
    switch (mode) {
    case StartupMode::automatic: return "auto";
    case StartupMode::replica: return "replica";
    case StartupMode::split: return "split";
    case StartupMode::disaggregate: return "disaggregate";
    }
    return "unknown";
}

// Match both CLI spellings. Family parsers and launchers use the same matcher and value parser.
[[nodiscard]] constexpr bool is_mode_option(std::string_view arg) noexcept {
    return arg == mode_option || arg.starts_with("--pair-mode=");
}

[[nodiscard]] inline StartupMode parse_mode(std::string_view value) {
    for (const auto mode : {StartupMode::automatic, StartupMode::replica, StartupMode::split, StartupMode::disaggregate})
        if (value == mode_name(mode)) return mode;
    throw std::invalid_argument("--pair-mode requires auto|replica|split|disaggregate");
}

// The one spelling both launchers (strix and strix-serve) forward to a family executable.
[[nodiscard]] inline std::string mode_argument(StartupMode mode) {
    return std::string(mode_option) + "=" + std::string(mode_name(mode));
}

template<class Next>
void take_mode(std::optional<StartupMode>& mode, std::string_view arg, Next&& next) {
    if (mode) throw std::invalid_argument("duplicate --pair-mode");
    mode = arg == mode_option ? parse_mode(next()) : parse_mode(arg.substr(mode_option.size() + 1U));
}

struct ModeInventory {
    std::function<deploy::Footprint(unsigned)> whole;
    std::function<deploy::Footprint(unsigned)> split;
    bool replica_bound = false;
    std::string_view split_form;
    bool disaggregate_bound = false;
};

struct ModeDecision {
    struct Observation { std::uint64_t total = 0, free = 0; std::string source = "unavailable"; };
    StartupMode requested = StartupMode::automatic;
    std::optional<StartupMode> preferred, effective;
    std::string reason, split_form;
    std::uint32_t context = 0, slots = 0;
    std::array<std::optional<deploy::RankBudget>, 2> whole, split;
    std::array<Observation, 2> memory;
    std::array<bool, 2> replicas{};
};

// Transmit the actual owner census from its worker. On asymmetric nodes the
// resolved tiling and workspace can differ even with the same model and switches.
// The selector only needs totals for mandatory and elastic extra owners.
inline std::function<deploy::Footprint(unsigned)> exchange_mode_owners(unsigned rank,
    const std::function<deploy::Footprint(unsigned)>& footprint, const deploy::Exchange& exchange) {
    if (rank > 1) throw std::invalid_argument("pair mode needs rank 0 or 1");
    struct Owners {
        std::uint64_t rank{}, weights{}, kv_per_token{}, kv_total{}, workspace{}, staging{}, extra{}, elastic{};
        std::array<char, 192> refusal{};
    };
    using Frame = ControlFrame<256>;
    Owners mine{};
    mine.rank = rank;
    try {
        const auto f = footprint(rank);
        mine.weights = f.weights;
        mine.kv_per_token = f.kv_per_token;
        mine.kv_total = f.kv_total;
        mine.workspace = f.workspace;
        mine.staging = f.staging;
        for (const auto& owner : f.extra) mine.extra = deploy::checked_add(mine.extra, owner.second);
        for (const auto& owner : f.elastic_extra) {
            const auto room = UINT64_MAX - mine.elastic;
            mine.elastic += std::min(room, owner.second);
        }
    } catch (const std::exception& e) {
        std::string_view reason(e.what());
        if (reason.empty()) reason = "owner census failed";
        std::copy_n(reason.begin(), std::min(reason.size(), mine.refusal.size() - 1), mine.refusal.begin());
    }
    const auto peer = Frame::decode<Owners>(Frame::exchange(Frame::encode<sizeof(Owners)>(mine), exchange));
    if (peer.rank != 1U - rank || peer.refusal.back())
        throw std::runtime_error("pair mode: incompatible peer owner census");
    const std::array all = rank == 0 ? std::array{mine, peer} : std::array{peer, mine};
    return [all](unsigned node) {
        const auto& owners = all.at(node);
        if (owners.refusal.front()) throw std::invalid_argument(owners.refusal.data());
        deploy::Footprint f;
        f.weights = owners.weights;
        f.kv_per_token = owners.kv_per_token;
        f.kv_total = owners.kv_total;
        f.workspace = owners.workspace;
        f.staging = owners.staging;
        f.extra.emplace_back("fixed_extra", owners.extra);
        f.elastic_extra.emplace_back("optional_cache", owners.elastic);
        return f;
    };
}

[[nodiscard]] inline std::uint64_t mode_margin(const deploy::Spec& spec) {
    deploy::validate_spec(spec);
    return static_cast<std::uint64_t>(std::ceil(spec.memory.margin_gib * 1073741824.0));
}

[[nodiscard]] inline std::vector<deploy::DeviceFacts> mode_inspection_devices(
    const deploy::Spec& spec, unsigned rank, const deploy::DeviceFacts& local) {
    if (rank > 1 || (!spec.devices.empty() && spec.devices.size() != 2))
        throw std::invalid_argument("pair inspection requires a two-rank inventory");
    if (!spec.devices.empty()) return deploy::inspection_devices(spec, rank, local);
    std::vector<deploy::DeviceFacts> devices(2);
    devices[rank] = local;
    return devices;
}

// The deployment/cache-admission ledger charges the complete fixed geometry before
// optional cache budgets. Never lower context or slots to make a mode fit.
[[nodiscard]] inline ModeDecision resolve_mode(StartupMode requested, std::span<const deploy::DeviceFacts> devices,
    std::uint32_t context, std::uint32_t slots, std::uint64_t margin, const ModeInventory& inventory) {
    ModeDecision d;
    d.requested = requested;
    d.context = context;
    d.slots = slots;
    d.split_form = inventory.split_form;
    if (!context || !slots) throw std::invalid_argument("pair mode needs positive context and slots");
    for (std::size_t node = 0; node < std::min(devices.size(), d.memory.size()); ++node)
        d.memory[node] = {devices[node].mem_total_bytes, devices[node].mem_free_bytes, devices[node].source};
    if (devices.size() != 2 || std::any_of(devices.begin(), devices.end(), [](const auto& device) {
            return !device.mem_total_bytes || device.mem_free_bytes > device.mem_total_bytes;
        })) {
        d.reason = "two valid device memory observations required";
        return d;
    }
    for (unsigned rank = 0; rank < 2; ++rank) {
        if (inventory.whole)
            d.whole[rank] = deploy::fit_rank(rank, rank, devices[rank], margin, context, slots,
                [&] { return inventory.whole(rank); });
        if (inventory.split)
            d.split[rank] = deploy::fit_rank(rank, rank, devices[rank], margin, context, slots,
                [&] { return inventory.split(rank); });
        d.replicas[rank] = d.whole[rank] && d.whole[rank]->fits;
    }
    const unsigned replicas = static_cast<unsigned>(d.replicas[0]) + static_cast<unsigned>(d.replicas[1]);
    const bool split_fits = d.split[0] && d.split[0]->fits && d.split[1] && d.split[1]->fits;
    d.preferred = requested;
    // auto: replicas when a whole model fits (no link traffic per token); otherwise the engine's split form. An
    // engine without a split form keeps the replica preference, so the receipt says the model fits nowhere.
    if (requested == StartupMode::automatic)
        d.preferred = replicas || inventory.split_form.empty() ? StartupMode::replica : StartupMode::split;
    switch (*d.preferred) {
    case StartupMode::replica:
        if (replicas && inventory.replica_bound) {
            d.effective = StartupMode::replica;
            d.reason = replicas == 2 ? "whole model fits on both nodes" : "whole model fits on one node";
        } else if (requested == StartupMode::automatic && split_fits && !inventory.split_form.empty()) {
            d.effective = StartupMode::split;
            d.reason = "replica executor unavailable; retaining admitted split executor";
        } else d.reason = replicas ? "replica executor unavailable" : "whole model fits on neither node";
        break;
    case StartupMode::split:
        if (inventory.split_form.empty()) d.reason = "split executor unavailable";
        else if (!split_fits) d.reason = "split footprint not admitted on both nodes";
        else {
            d.effective = StartupMode::split;
            d.reason = "split footprint fits on both nodes";
        }
        break;
    case StartupMode::disaggregate:
        if (!inventory.disaggregate_bound) d.reason = "disaggregate executor unavailable";
        else if (replicas != 2) d.reason = "disaggregate requires the whole model to fit on both nodes";
        else {
            d.effective = StartupMode::disaggregate;
            d.reason = "both handoff participants fit";
        }
        break;
    case StartupMode::automatic: break;
    }
    return d;
}

// A family whose replica executor runs its split program with both ranks in one process (an in-process pair on one
// node) charges every owner of both ranks on that node: weights, the complete state reservation, workspaces, staging and
// extras. The replica then executes the split arithmetic, so its tokens are the split pair's tokens.
[[nodiscard]] inline deploy::Footprint co_resident_footprint(const deploy::Footprint& first, const deploy::Footprint& second,
                                                            std::uint32_t context, std::uint32_t slots) {
    const auto kv = [&](const deploy::Footprint& f) {
        return f.kv_total ? f.kv_total : deploy::checked_mul(deploy::checked_mul(f.kv_per_token, context), slots);
    };
    deploy::Footprint out;
    out.weights = deploy::checked_add(first.weights, second.weights);
    out.kv_per_token = deploy::checked_add(first.kv_per_token, second.kv_per_token);
    out.kv_total = deploy::checked_add(kv(first), kv(second));
    out.workspace = deploy::checked_add(first.workspace, second.workspace);
    out.staging = deploy::checked_add(first.staging, second.staging);
    for (const auto* f : {&first, &second}) {
        out.extra.insert(out.extra.end(), f->extra.begin(), f->extra.end());
        out.elastic_extra.insert(out.elastic_extra.end(), f->elastic_extra.begin(), f->elastic_extra.end());
    }
    return out;
}

// A refused deployment plan refuses every mode: inspection and execution report the plan's reason and no mode runs
// (the selector never sizes a geometry the plan did not admit).
[[nodiscard]] inline ModeDecision refused_mode(StartupMode requested, std::uint32_t context, std::uint32_t slots, std::string reason) {
    ModeDecision d;
    d.requested = requested;
    d.context = context;
    d.slots = slots;
    d.reason = std::move(reason);
    return d;
}
[[nodiscard]] inline ModeDecision plan_refused_mode(StartupMode requested, const deploy::Plan& plan) {
    return refused_mode(requested, plan.chosen.context ? plan.chosen.context : plan.requested.context,
        plan.chosen.slots ? plan.chosen.slots : plan.requested.slots,
        "deployment plan refused: " + (plan.refusal.empty() ? std::string("no candidate admitted") : plan.refusal));
}

// The process status of a --print-effective-config inspection: 0 exactly when the live launch would start a mode.
[[nodiscard]] inline int inspection_status(const ModeDecision& d) noexcept { return d.effective ? 0 : 2; }

// One admitted plan for inspection and execution. A family that takes --deploy with --pair-mode resolves the
// deployment plan first and hands its geometry to resolve_mode, so the decision charges exactly what the plan admitted.
struct PlanGeometry { std::uint32_t context = 0, slots = 0; };

// launch_context: the context the engine will actually run when it does not apply the plan's context itself; a plan
// that resolved another context is refused (pin the same value in the manifest and on the command line).
[[nodiscard]] inline PlanGeometry plan_geometry(const deploy::Plan& plan, std::optional<std::uint64_t> launch_context = std::nullopt) {
    if (plan.refused) throw std::invalid_argument("--pair-mode: deployment plan refused: " + plan.refusal);
    if (!plan.chosen.context || !plan.chosen.slots) throw std::invalid_argument("--pair-mode: deployment plan has no geometry");
    if (launch_context && *launch_context != plan.chosen.context)
        throw std::invalid_argument("--pair-mode: the deployment plan resolved context " + std::to_string(plan.chosen.context) +
            ", the launch runs " + std::to_string(*launch_context) + "; pin the same context in the manifest and on the command line");
    return {plan.chosen.context, plan.chosen.slots};
}

// Execution check: the plan the launch applies is the one the decision charged.
inline void require_plan_matches(const ModeDecision& decision, const deploy::Plan& plan) {
    const auto g = plan_geometry(plan);
    if (g.context != decision.context || g.slots != decision.slots)
        throw std::invalid_argument("--pair-mode: the deployment plan resolved context " + std::to_string(g.context) + " and " +
            std::to_string(g.slots) + " slots, the pair-mode decision admitted " + std::to_string(decision.context) + " and " +
            std::to_string(decision.slots) + "; pin both in the deployment manifest");
}

[[nodiscard]] inline serve::Json mode_json(const ModeDecision& d) {
    using serve::Json;
    auto result = Json::object();
    result.set("schema", Json("strix-pair-mode/v1"));
    result.set("requested", Json(std::string(mode_name(d.requested))));
    result.set("preferred", Json(d.preferred ? std::string(mode_name(*d.preferred)) : "pending"));
    const auto unavailable = d.preferred ? "refused" : "pending";
    result.set("effective", Json(d.effective ? mode_name(*d.effective) : unavailable));
    result.set("reason", Json(d.reason));
    result.set("split_form", Json(d.split_form));
    result.set("context", Json(static_cast<std::uint64_t>(d.context)));
    result.set("slots", Json(static_cast<std::uint64_t>(d.slots)));
    const auto budget_json = [](const deploy::RankBudget& b) {
        auto budget = Json::object();
        budget.set("total_bytes", Json(b.total_bytes));
        budget.set("free_bytes", Json(b.free_bytes));
        budget.set("margin_bytes", Json(b.margin_bytes));
        budget.set("weights_bytes", Json(b.footprint.weights));
        budget.set("kv_bytes", Json(b.kv_bytes));
        budget.set("workspace_bytes", Json(b.footprint.workspace));
        budget.set("staging_bytes", Json(b.footprint.staging));
        budget.set("required_bytes", Json(b.required_bytes));
        budget.set("free_after_bytes", Json(b.free_after_bytes));
        budget.set("fits", Json(b.fits));
        budget.set("reason", Json(b.reason));
        return budget;
    };
    Json::Array nodes;
    for (unsigned rank = 0; rank < 2; ++rank) {
        auto node = Json::object();
        node.set("rank", Json(static_cast<std::uint64_t>(rank)));
        node.set("memory_source", Json(d.memory[rank].source));
        node.set("total_bytes", Json(d.memory[rank].total));
        node.set("free_bytes", Json(d.memory[rank].free));
        const char* role = "idle";
        if (d.effective == StartupMode::split) role = "split";
        if (d.effective == StartupMode::replica && d.replicas[rank]) role = "replica";
        if (d.effective == StartupMode::disaggregate) role = "handoff";
        node.set("role", Json(role));
        if (d.whole[rank]) node.set("whole", budget_json(*d.whole[rank]));
        if (d.split[rank]) node.set("split", budget_json(*d.split[rank]));
        nodes.push_back(std::move(node));
    }
    result.set("nodes", Json(std::move(nodes)));
    return result;
}

// Compare the rank-ordered decision before either rank starts a route with its
// own protocol. The existing deploy agreement checks a fixed-length digest.
inline void agree_mode(const ModeDecision& decision, std::string_view execution, const deploy::Exchange& exchange) {
    deploy::Plan agreement;
    agreement.requested.model = execution;
    agreement.route_json = mode_json(decision).dump();
    deploy::agree_plan(agreement, exchange);
}

inline void receipt_mode(std::ostream& out, const ModeDecision& decision) {
    out << "pair-mode " << mode_json(decision).dump() << '\n';
}

} // namespace strix::pair
