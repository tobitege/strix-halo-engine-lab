// Host half of the HIP spec executor: binds the launches of a compiled stage program to the binders registered for
// the catalogue rows the lowering resolved (executor_hip.hpp). No HIP runtime here, so it is host-testable.
#include "executor_hip.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::exec {
namespace {

std::string_view native_mode(graph::Op op) noexcept {
    switch (op) {
    case graph::Op::copy: return "copy";
    case graph::Op::clear: return "clear";
    case graph::Op::upload: return "upload";
    case graph::Op::download: return "download";
    default: return {};
    }
}

// Native commands bind under the pseudo launcher "native" with the op name as mode.
std::pair<std::string_view, std::string_view> launcher_of(const LoweredStage& stage) noexcept {
    if (stage.kind == LowerKind::native) return {"native", native_mode(stage.op)};
    if (!stage.entry) return {};
    return {stage.entry->launcher->symbol, stage.entry->launcher->mode};
}

const HipStageBinder* binder_for(const LoweredStage& stage, std::span<const HipStageBinder> binders) noexcept {
    const auto [symbol, mode] = launcher_of(stage);
    if (symbol.empty()) return nullptr;
    const auto it = std::ranges::find_if(binders, [&](const HipStageBinder& b) {
        return b.symbol == symbol && b.mode == mode && b.bind;
    });
    return it == binders.end() ? nullptr : &*it;
}

} // namespace

std::vector<std::string> unbound_stages(const Lowering& lowering, std::span<const HipStageBinder> binders) {
    std::vector<std::string> out;
    for (const auto& stage : lowering.stages) {
        if (stage.kind == LowerKind::fused || binder_for(stage, binders)) continue;
        const auto [symbol, mode] = launcher_of(stage);
        out.push_back(stage.graph + "/" + stage.stage + " " +
                      (symbol.empty() ? std::string("<no catalogue row>") : std::string(symbol) + "/" + std::string(mode)));
    }
    return out;
}

KernelResolver hip_stage_resolver(const Lowering& lowering, std::vector<HipStageBinder> binders) {
    if (!lowering.complete()) throw std::invalid_argument("HIP spec lowering left an op unlowered: " + lowering.missing.front());
    return [&lowering, binders = std::move(binders)](const LaunchBindingRequest& request) -> KernelBinding {
        if (request.launch.stages.empty()) throw std::invalid_argument("HIP spec launch without a stage");
        const auto index = request.launch.stages.front().instance;
        if (index >= request.plan.instances.size()) throw std::invalid_argument("HIP spec launch stage out of range");
        const auto& instance = request.plan.instances[index];
        const auto found = std::ranges::find_if(lowering.stages, [&](const LoweredStage& s) {
            return s.stage == instance.decl->id && s.format == instance.format && s.kind != LowerKind::fused;
        });
        if (found == lowering.stages.end())
            throw std::invalid_argument("HIP spec stage not lowered: " + std::string(instance.decl->id));
        const auto* binder = binder_for(*found, binders);
        if (!binder) {
            const auto [symbol, mode] = launcher_of(*found);
            throw std::invalid_argument("no HIP binder for stage " + found->stage + " (" + std::string(symbol) + "/" +
                                        std::string(mode) + ")");
        }
        auto bound = binder->bind(request, *found);
        if (found->entry && bound.identity.empty()) bound.identity = std::string(found->entry->identity);
        return bound;
    };
}

} // namespace strix::exec
