#pragma once

#include "executor_cuda_binding.hpp"
#include "native_launch_contract.hpp"
#include "row_epilogue_plan.hpp"
#include "visit_cut_switch.hpp"
#include "strix/exec/compiler.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace strix::exec {

// One cut group of a recipe (row_epilogue_plan.hpp, visit cut) offered to a backend for one fused launch: the
// bindings of its launches in launch order. Recipe leaves write caller-bound buffers, so a fused body stores every
// member's outputs; `publish` (indices into `prologue`) only marks the stores the plan itself declares as read outside.
struct CudaCutMembers {
    std::span<const KernelBinding* const> prologue;
    const KernelBinding* anchor = nullptr;
    std::span<const KernelBinding* const> epilogue;
    std::span<const std::uint32_t> publish;
    std::int32_t visit = -1;
};

struct CudaCutResult {
    std::uint32_t launches_before = 0;  // nodes of the recipe (kernels, native transfers, host actions)
    std::uint32_t launches_target = 0;  // one per cut group plus the kept nodes
    std::uint32_t launches_after = 0;   // after the groups a fused body exists for were joined
    std::uint32_t groups = 0, fused = 0;
};

// The persistent-visit policy of a device from the resolved switch and the device's measured costs
// (visit_cut::persistent()): plan_persistent_visits chooses it only on SM120 with a launch dearer than a barrier.
[[nodiscard]] inline PersistentVisitPolicy persistent_visit_policy(const visit_cut::PersistentCost& cost,
                                                                  device::ArchMask arch) noexcept {
    return {cost.requested, arch, cost.launch_us, cost.barrier_us};
}

struct CudaRecipeProgram {
    Program program;
    CudaProgramBinding binding;
    std::vector<BoundEntryCost> entry_costs;  // Diagnostic facts in program launch order.
};

// Lower the main schedule and its explicitly joined cache branches.
// Several leaves may share a semantic stage or visit. Each capturable leaf
// emits one CUDA node with its own grid and dependency.
class CudaProgramRecipe {
public:
    explicit CudaProgramRecipe(bool tapped = false) : tapped_(tapped) {}

    void visit(std::int32_t logical) {
        if (logical < -1) throw std::invalid_argument("invalid CUDA recipe visit");
        visit_ = logical;
    }

    void stage(std::string_view semantic) { stage_ = semantic; }
    // The labels the next leaf receives (a deferring adapter restores them after emitting a held leaf).
    [[nodiscard]] std::string_view stage_label() const noexcept { return stage_; }
    [[nodiscard]] std::int32_t visit_label() const noexcept { return visit_; }

    // The emitter supplies geometry and arguments for the declared width.
    // Existing scalar emitters leave the width at its default.
    void kernel(KernelBinding binding, std::uint32_t rows = 1) {
        if (!binding.fn || binding.identity.empty() || binding.predicted.launches > 1U)
            throw std::invalid_argument("CUDA recipe kernel requires one launch thunk");
        const bool pdl = use_pdl(binding.pdl);
        append(std::move(binding), CudaNodeKind::kernel, graph::Op::elementwise, rows, pdl);
    }

    // A bound native contract is authoritative. Older emitters can still
    // describe synthetic or unconverted bindings with their schedule bit.
    void native_kernel(KernelBinding binding, bool legacy_pdl, std::uint32_t rows = 1) {
        if (binding.pdl.wait == PdlWait::undeclared && binding.pdl.opt_out == PdlOptOut::none)
            kernel(std::move(binding), legacy_pdl, rows);
        else
            kernel(std::move(binding), rows);
    }

    // Compatibility for adapters which declare their schedule at the call
    // site. An explicit true was their assertion of a wait in the thunk.
    // A native binding with a declared contract still has to agree.
    void kernel(KernelBinding binding, bool legacy_pdl, std::uint32_t rows = 1) {
        if (legacy_pdl) {
            if (binding.pdl.wait == PdlWait::undeclared) binding.pdl.wait = PdlWait::before_step_io;
            if (binding.pdl.wait != PdlWait::before_step_io || binding.pdl.opt_out != PdlOptOut::none)
                throw std::invalid_argument("explicit CUDA PDL edge conflicts with the kernel wait contract");
        } else if (binding.pdl.opt_out == PdlOptOut::none) {
            binding.pdl.opt_out = PdlOptOut::legacy_schedule;
        }
        kernel(std::move(binding), rows);
    }

    // Record a cache-only branch after the last main node. A future main
    // node must join it before reusing the predictor's input storage.
    void prefetch(KernelBinding binding, std::uint32_t rows = 1) {
        if (tapped_ || last_main_ == no_launch || pending_prefetch_ != no_launch ||
            !binding.fn || !binding.capturable || binding.identity.empty() || binding.predicted.launches != 1U)
            throw std::invalid_argument("invalid CUDA prefetch sidecar");
        binding.pdl = {PdlWait::absent, PdlOptOut::cache_hint};
        append(std::move(binding), CudaNodeKind::kernel, graph::Op::elementwise, rows, false, false, true);
    }

    void join_prefetch() noexcept { join_prefetch_ = pending_prefetch_ != no_launch; }

    // X2c's eager thunk slot can also dispatch a synchronous host action.
    // Such an action is a recipe leaf but issues no kernel and cannot capture.
    void host_action(KernelBinding binding, std::uint32_t rows = 1) {
        if (!tapped_ || !binding.fn || binding.identity.empty() || binding.predicted.launches != 0U)
            throw std::invalid_argument("invalid CUDA recipe host action");
        binding.capturable = false;
        binding.pdl = {PdlWait::absent, PdlOptOut::host_action};
        append(std::move(binding), CudaNodeKind::kernel, graph::Op::elementwise, rows, false, true);
    }

    void copy(CudaNodeKind kind, CudaCopyArgs args, std::uint32_t rows = 1) {
        if ((kind != CudaNodeKind::copy_d2d && kind != CudaNodeKind::copy_d2h_pinned) ||
            !args.destination || !args.source || args.bytes == 0)
            throw std::invalid_argument("invalid CUDA recipe copy binding");
        if (kind == CudaNodeKind::copy_d2d)
            append(native("cuda-native-copy-d2d-v1", args), kind, graph::Op::copy, rows, false);
        else
            append(native("cuda-native-copy-d2h-v1", args), kind, graph::Op::download, rows, false);
    }

    void clear(CudaMemsetArgs args, std::uint32_t rows = 1) {
        if (!args.destination || args.bytes == 0)
            throw std::invalid_argument("invalid CUDA recipe memset binding");
        append(native("cuda-native-memset-v1", args), CudaNodeKind::memset, graph::Op::clear, rows, false);
    }

    // The matrix-stage declaration of the next leaf (linear, attend, select, head): the anchor a visit cut joins the
    // neighbouring row-local leaves to. Undeclared kernels are row work that waits for a whole row.
    void declare(graph::Op op, std::string_view form = {}) {
        declared_ = op;
        declared_form_ = form;
    }

    // The visit cut of this recipe: `classify(identity)` supplies the stage of a leaf that carries no declaration
    // (std::pair<graph::Op, std::string_view>; the form's storage outlives the call).
    template <class Classify>
    [[nodiscard]] VisitCut visit_cut(const Classify& classify) const {
        std::vector<graph::StageDecl> global, trunk;
        global.reserve(nodes_.size());
        trunk.reserve(nodes_.size());
        graph::LaunchPlan plan;
        for (const auto& node : nodes_) {
            // A native transfer or memset is no kernel body: it keeps its node, and nothing moves across it.
            // A host action issues no kernel either.
            const bool body = node.kind == CudaNodeKind::kernel && !node.host_action;
            auto op = body ? node.op : graph::Op::copy;
            std::string_view form = body ? std::string_view(node.form) : detail::native_transfer_form;
            if (body && !node.declared) std::tie(op, form) = classify(node.kernel.identity);
            graph::Launch launch{.entry = node.kernel.identity, .layer = node.visit, .rows = node.rows,
                                .stream = static_cast<std::uint8_t>(node.prefetch), .after = node.after,
                                .sidecar = node.prefetch};
            if (!node.prefetch) {
                auto& table = node.visit < 0 ? global : trunk;
                table.push_back({.id = node.id, .op = op, .form = form, .entry = node.kernel.identity, .out = node.id});
                launch.stages.push_back(static_cast<std::uint32_t>(plan.instances.size()));
                plan.instances.push_back({&table.back(), node.visit, graph::Format::none});
            }
            if (node.cross_stream != no_launch) launch.wait_for.push_back(node.cross_stream);
            plan.launches.push_back(std::move(launch));
        }
        return plan_visit_cut(plan);
    }

    // Consume a visit cut: every group `fuse(CudaCutMembers)` returns a binding for becomes that one launch at the
    // group's place; a group without a fused body keeps its launches. Launch order is unchanged, and a fused body runs
    // its members' inline functions in that order, so the program's bits are those of the split recipe. A cut with no
    // fused group leaves the recipe as it was.
    template <class Fuse>
    CudaCutResult apply_visit_cut(const VisitCut& cut, const Fuse& fuse) {
        const auto count = static_cast<std::uint32_t>(nodes_.size());
        if (cut.today.size() != count || declared_ || join_prefetch_)
            throw std::invalid_argument("visit cut does not belong to this CUDA recipe, or a leaf label is pending");
        const auto saved = *this;  // a throwing fuser leaves the recipe as it was
        try {
            return replay_visit_cut(cut, fuse, count);
        } catch (...) {
            *this = saved;
            throw;
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }

private:
    template <class Fuse>
    CudaCutResult replay_visit_cut(const VisitCut& cut, const Fuse& fuse, std::uint32_t count) {
        CudaCutResult result;
        result.launches_before = cut.kernels_before();
        result.launches_target = cut.kernels_after();
        result.groups = static_cast<std::uint32_t>(cut.groups.size());
        std::vector<const CutGroup*> starts(count, nullptr);
        for (const auto& group : cut.groups) {
            const auto first = group.prologue.empty() ? group.anchor : group.prologue.front();
            const auto last = group.epilogue.empty() ? group.anchor : group.epilogue.back();
            if (first >= count || last >= count || last - first + 1U != group.prologue.size() + 1U + group.epilogue.size())
                throw std::invalid_argument("visit cut group is not a contiguous CUDA recipe range");
            if (last != first) starts[first] = &group;
        }
        auto old = std::move(nodes_);
        const auto stage = std::move(stage_);
        const auto visit = visit_;
        nodes_.clear();
        last_main_ = pending_prefetch_ = no_launch;
        join_prefetch_ = false;
        for (std::uint32_t i = 0; i < count; ++i) {
            if (const auto* group = starts[i]) {
                std::vector<const KernelBinding*> prologue, epilogue;
                std::vector<std::uint32_t> publish;
                for (const auto p : group->prologue) {
                    if (std::ranges::find(group->publish, p) != group->publish.end())
                        publish.push_back(static_cast<std::uint32_t>(prologue.size()));
                    prologue.push_back(&old[p].kernel);
                }
                for (const auto e : group->epilogue) epilogue.push_back(&old[e].kernel);
                const auto& anchor = old[group->anchor];
                std::optional<KernelBinding> fused =
                    fuse(CudaCutMembers{prologue, &anchor.kernel, epilogue, publish, anchor.visit});
                if (fused) {
                    if (!fused->fn || fused->identity.empty() || fused->predicted.launches > 1U)
                        throw std::invalid_argument("fused CUDA cut group requires one launch thunk");
                    stage_ = anchor.stage;
                    visit_ = anchor.visit;
                    if (anchor.declared) declare(anchor.op, anchor.form);
                    const bool pdl = use_pdl(fused->pdl);
                    append(std::move(*fused), CudaNodeKind::kernel, graph::Op::elementwise, anchor.rows, pdl);
                    ++result.fused;
                    i += static_cast<std::uint32_t>(group->prologue.size() + group->epilogue.size());
                    continue;
                }
            }
            auto& node = old[i];
            stage_ = std::move(node.stage);
            visit_ = node.visit;
            node.kernel.chain_identity = std::move(node.chain);
            if (node.declared) declare(node.op, node.form);
            if (!node.prefetch && node.cross_stream != no_launch) join_prefetch();
            append(std::move(node.kernel), node.kind, node.op, node.rows, node.pdl, node.host_action, node.prefetch);
        }
        stage_ = stage;
        visit_ = visit;
        result.launches_after = static_cast<std::uint32_t>(nodes_.size());
        return result;
    }

public:

    [[nodiscard]] CudaRecipeProgram compile(ProgramKey key, CudaReadback readback = CudaReadback::bound) const {
        if (nodes_.empty() || key.tap != tapped_) throw std::invalid_argument("invalid CUDA recipe or tap key");
        if (pending_prefetch_ != no_launch) throw std::invalid_argument("unjoined CUDA prefetch branch");
        cuda_detail::validate_step_width(key);
        for (const auto& node : nodes_) {
            if (node.rows != key.rows)
                throw std::invalid_argument("CUDA recipe width unsupported at " + node.id +
                    ": requested R=" + std::to_string(key.rows) + ", bound R=" + std::to_string(node.rows));
        }
        std::vector<graph::StageDecl> global;
        std::vector<graph::StageDecl> trunk;
        global.reserve(nodes_.size());
        trunk.reserve(nodes_.size());
        graph::LaunchPlan plan;
        plan.instances.reserve(nodes_.size());
        plan.launches.reserve(nodes_.size());
        CudaProgramBinding binding;
        binding.readback = readback;
        binding.nodes.reserve(nodes_.size());
        std::int32_t max_visit = -1;
        for (std::uint32_t i = 0; i < nodes_.size(); ++i) {
            const auto& node = nodes_[i];
            std::vector<std::uint32_t> stages;
            if (!node.prefetch) {
                auto& table = node.visit < 0 ? global : trunk;
                max_visit = std::max(max_visit, node.visit);
                const auto form = node.kind == CudaNodeKind::kernel ? std::string_view{} : detail::native_transfer_form;
                table.push_back({.id = node.id, .op = node.kind == CudaNodeKind::kernel ? graph::Op::elementwise : node.op,
                                 .form = form, .entry = node.kernel.identity,
                                 .out = node.id});
                stages.push_back(static_cast<std::uint32_t>(plan.instances.size()));
                plan.instances.push_back({&table.back(), node.visit, graph::Format::none});
            }
            graph::Launch launch{.entry = node.kernel.identity, .stages = std::move(stages), .layer = node.visit,
                                .rows = key.rows, .stream = static_cast<std::uint8_t>(node.prefetch),
                                .after = node.after, .sidecar = node.prefetch, .dependent = node.pdl_edge};
            CudaNodeBinding bound{node.kind, {}};
            if (node.after != no_launch)
                bound.after.push_back({node.after, node.pdl_edge ? CudaEdgeKind::programmatic : CudaEdgeKind::completion});
            if (node.cross_stream != no_launch) {
                launch.wait_for.push_back(node.cross_stream);
                bound.after.push_back({node.cross_stream, CudaEdgeKind::completion});
            }
            plan.launches.push_back(std::move(launch));
            binding.nodes.push_back(std::move(bound));
        }

        graph::validate_plan(plan);
        const auto visits = max_visit < 0 ? 0U : static_cast<std::uint32_t>(max_visit) + 1U;
        const graph::StageGraph declaration{.before = global, .layer = trunk, .layers = std::vector<graph::Traits>(visits)};
        const Compiler compiler(declaration,
            [](const ProgramKey&, const graph::Instance&) { return BufferLayout{BufferStorage::external}; },
            [this](const LaunchBindingRequest& request) { return nodes_[request.launch_index].kernel; });
        auto program = compiler.compile(key, plan);
        std::vector<BoundEntryCost> entry_costs;
        entry_costs.reserve(nodes_.size());
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            entry_costs.push_back(nodes_[i].kernel.entry_cost);
            if (nodes_[i].host_action) {
                program.launches[i].kernels = 0;
                --program.predicted.launches;
            }
        }
        cuda_detail::validate_plan(program, binding);
        return {std::move(program), std::move(binding), std::move(entry_costs)};
    }

private:
    static bool use_pdl(PdlLeaf policy) {
        switch (policy.wait) {
        case PdlWait::undeclared:
        case PdlWait::before_step_io:
        case PdlWait::absent: break;
        default: throw std::invalid_argument("invalid CUDA PDL wait declaration");
        }
        switch (policy.opt_out) {
        case PdlOptOut::none:
            if (policy.wait != PdlWait::before_step_io)
                throw std::invalid_argument("CUDA PDL leaf requires a grid dependency wait before step I/O");
            return true;
        case PdlOptOut::kernel_without_wait:
            if (policy.wait != PdlWait::absent)
                throw std::invalid_argument("CUDA PDL opt-out requires a body without a grid dependency wait");
            return false;
        case PdlOptOut::legacy_schedule:
        case PdlOptOut::native_transfer:
        case PdlOptOut::host_action:
        case PdlOptOut::cache_hint:
            return false;
        }
        throw std::invalid_argument("invalid CUDA PDL opt-out reason");
    }

    struct Node {
        std::string id;
        KernelBinding kernel;
        CudaNodeKind kind;
        graph::Op op;
        std::int32_t visit;
        std::uint32_t rows;
        bool pdl_edge;
        bool host_action;
        bool prefetch;
        std::uint32_t after;
        std::uint32_t cross_stream;
        // What a visit cut replays: the caller's labels and the leaf as it was handed to append().
        std::string stage, chain, form;
        bool pdl, declared;
    };

    template <class Args>
    static KernelBinding native(std::string_view identity, const Args& args) {
        KernelBinding result;
        result.identity = result.exact_identity = identity;
        result.pdl = {PdlWait::absent, PdlOptOut::native_transfer};
        const auto bytes = std::as_bytes(std::span(&args, 1U));
        result.args.assign(bytes.begin(), bytes.end());
        return result;
    }

    void append(KernelBinding kernel, CudaNodeKind kind, graph::Op op, std::uint32_t rows, bool pdl,
                bool host_action = false, bool prefetch = false) {
        if (nodes_.size() >= no_launch - 1U) throw std::length_error("CUDA recipe node limit exceeded");
        // A predecessor without a trigger releases the edge on termination
        // of all its blocks. Transfers and tapped schedules keep completion.
        const bool pdl_edge = !tapped_ && pdl && last_main_ != no_launch &&
            nodes_[last_main_].kind == CudaNodeKind::kernel;
        const auto index = static_cast<std::uint32_t>(nodes_.size());
        const auto after = prefetch ? no_launch : last_main_;
        const auto cross_stream = prefetch ? last_main_ : join_prefetch_ ? pending_prefetch_ : no_launch;
        auto chain = kernel.chain_identity;
        const bool declared = kind == CudaNodeKind::kernel && declared_.has_value();
        if (declared) op = *declared_;
        std::string form(declared ? declared_form_ : std::string_view{});
        declared_.reset();
        declared_form_ = {};
        std::string tagged_chain(tapped_ ? detail::cuda_eager_recipe : detail::cuda_capture_recipe);
        tagged_chain += pdl_edge ? "programmatic/" : "completion/";
        if (prefetch) tagged_chain += "cache-sidecar/";
        else if (cross_stream != no_launch) tagged_chain += "cache-join/";
        tagged_chain += kernel.chain_identity;
        kernel.chain_identity = std::move(tagged_chain);
        auto id = stage_.empty() ? kernel.identity : stage_;
        id += '/';
        id += std::to_string(nodes_.size());
        nodes_.push_back({std::move(id), std::move(kernel), kind, op, visit_, rows, pdl_edge, host_action,
                          prefetch, after, cross_stream, stage_, std::move(chain), std::move(form), pdl, declared});
        if (prefetch) {
            pending_prefetch_ = index;
        } else {
            last_main_ = index;
            if (join_prefetch_) pending_prefetch_ = no_launch;
            join_prefetch_ = false;
        }
    }

    std::vector<Node> nodes_;
    std::string stage_;
    std::int32_t visit_ = -1;
    bool tapped_;
    std::uint32_t last_main_ = no_launch;
    std::uint32_t pending_prefetch_ = no_launch;
    bool join_prefetch_ = false;
    std::optional<graph::Op> declared_;
    std::string declared_form_;
};

}  // namespace strix::exec
