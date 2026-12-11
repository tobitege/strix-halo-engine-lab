#include "row_epilogue_plan.hpp"

#include "strix/engine_profile.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace strix::exec {
namespace {

using namespace graph;

struct Use {
    std::uint32_t reader = no_launch;
    bool shared = false;
};

// Track versions by declaration order, so a read/write of the same named
// value consumes the previous writer. A second input port also counts as a use.
std::vector<Use> uses(std::span<const Instance> stages) {
    std::map<std::string_view, std::uint32_t> writers;
    std::vector<Use> result(stages.size());
    for (std::uint32_t i = 0; i < stages.size(); ++i) {
        const auto& stage = *stages[i].decl;
        for (const auto input : stage.in) {
            const auto writer = writers.find(input);
            if (writer == writers.end()) continue;
            auto& use = result[writer->second];
            if (use.reader != no_launch) use.shared = true;
            use.reader = i;
        }
        if (!stage.out.empty()) writers[stage.out] = i;
    }
    return result;
}

bool single_job(const Launch& launch) {
    return launch.kernels == 1 && launch.stages.size() == 1 && launch.epilogue.empty();
}

bool matches(const StageDecl& stage, ChainStageContract contract) {
    return !contract.entry.empty() && stage.entry == contract.entry && stage.numeric == contract.numeric;
}

bool row_tail(Form form) {
    switch (form) {
    case Form::store_f32:
    case Form::store_bf16:
    case Form::store_f16:
    case Form::residual_add:
    case Form::residual_add_round_bf16:
    case Form::scale_const:
    case Form::scale_layer:
    case Form::bias_add:
    case Form::softcap:
    case Form::quant_a8g32:
        return true;
    default:
        return false;
    }
}

// Derive the ordered tail from graph edges before consulting numerical
// capabilities. Adjacent incumbent leaves keep every auxiliary input ready.
std::size_t candidate_tails(const LaunchPlan& plan, std::span<const Use> readers,
                            std::span<const Launch> launches, const StageDecl& head) {
    auto source = launches.front().stages.front();
    std::size_t count = 0;
    for (const auto& tail : launches.subspan(1)) {
        if (count == Chain{}.links.size() || !single_job(tail) || tail.layer != launches.front().layer) break;
        const auto index = tail.stages.front();
        const auto& stage = *plan.instances[index].decl;
        if (index != source + 1U || readers[source].shared || readers[source].reader != index ||
            stage.in[0].empty() || stage.in[0] != plan.instances[source].decl->out ||
            (stage.op != Op::elementwise && stage.op != Op::combine) || stage.reduce || stage.leaves != 0 ||
            stage.site != head.site || stage.rows != head.rows || stage.split != head.split ||
            stage.pos != head.pos || stage.out.empty() || !row_tail(parse_form(stage.form).value_or(Form::none))) break;
        source = index;
        ++count;
    }
    return count;
}

bool matches(const RowEpilogueVariant& variant, const LaunchPlan& plan, std::span<const Launch> launches) {
    const auto& instance = plan.instances[launches.front().stages.front()];
    const auto& head = *instance.decl;
    if (variant.rows != launches.front().rows || variant.head_format != instance.format ||
        variant.output_width != head.operand.rows || variant.input_width != head.operand.cols ||
        variant.key.op != head.op || !matches(head, variant.head)) return false;
    for (std::size_t i = 0; i < variant.steps.size(); ++i) {
        const auto& step = variant.steps[i];
        const auto& tail = *plan.instances[launches[i + 1U].stages.front()].decl;
        if (!matches(tail, step.incumbent) || tail.form != form_name(step.link.form) || step.link.arg >= 4)
            return false;
    }
    return true;
}

struct Choice {
    const RowEpilogueVariant* variant = nullptr;
    const KernelEntry* entry = nullptr;
    std::size_t count = 0;
};

Choice choose(const Catalog& catalog, const RowEpilogueRequest& request, const LaunchPlan& plan,
              std::span<const Use> readers, std::span<const Launch> launches) {
    const auto& launch = launches.front();
    if (launch.layer < 0 || !single_job(launch)) return {};
    const auto& head = *plan.instances[launch.stages.front()].decl;
    if ((head.op != Op::linear && head.op != Op::combine) || head.rows != Rows::per_row ||
        head.split != Split::none || head.leaves != 0 || head.reduce ||
        head.operand.items != 1 || head.operand.read != 1) return {};
    const auto tails = candidate_tails(plan, readers, launches, head);
    const bool allow_fast = request.tier == profile::Name::fast || request.tier == profile::Name::turbo;
    Choice best;
    for (const auto& variant : request.variants) {
        const auto count = variant.steps.size();
        if (count == 0 || count > tails || count < best.count || variant.arch != request.arch ||
            !matches(variant, plan, launches)) continue;
        const auto found = catalog.find(variant.key, request.arch);
        if (found.size() != 1 || found.front()->launcher->max_rows < request.rows ||
            found.front()->pack != exec::Pack::none) continue;
        const auto* entry = found.front();
        const bool exact = entry->exact == lever::Exactness::bitwise;
        if (exact ? variant.exact_fixture.empty() : (!allow_fast || !variant.exact_fixture.empty())) continue;
        if (count == best.count && (!exact || best.entry->exact == lever::Exactness::bitwise)) continue;
        best = {&variant, entry, count};
    }
    return best;
}

}  // namespace

RowEpiloguePlan plan_row_epilogues(const graph::StageGraph& graph, const Catalog& catalog,
                                  const RowEpilogueRequest& request) {
    if (request.incumbent.mode != Fusion::today) throw std::invalid_argument("row epilogue requires check mode");
    RowEpiloguePlan result{launch_plan(graph, request.slot, request.rows, request.incumbent), {}};
    auto incumbent = std::move(result.graph.launches);
    result.graph.launches.clear();
    result.graph.launches.reserve(incumbent.size());
    result.selections.reserve(incumbent.size());
    const auto readers = uses(result.graph.instances);
    for (std::size_t i = 0; i < incumbent.size();) {
        const auto remaining = std::span(incumbent).subspan(i);
        const auto choice = choose(catalog, request, result.graph, readers, remaining);
        auto launch = std::move(incumbent[i]);
        RowEpilogueSelection selection;
        if (choice.entry) {
            Chain chain{};
            for (std::size_t n = 0; n < choice.count; ++n) {
                chain.links[chain.count++] = choice.variant->steps[n].link;
                launch.epilogue.push_back(remaining[n + 1U].stages.front());
            }
            launch.entry = launch.job_keys[0] = choice.entry->identity;
            launch.epilogue_chain[0] = result.graph.chains.intern(chain);
            selection = {choice.entry, choice.variant->exact_fixture};
        }
        result.graph.launches.push_back(std::move(launch));
        result.selections.push_back(selection);
        i += 1U + choice.count;
    }
    validate_plan(result.graph);
    return result;
}

bool matrix_stage(graph::Op op) noexcept {
    switch (op) {
    case Op::linear:
    case Op::attend:
    case Op::select:
    case Op::head:
        return true;
    default:
        return false;
    }
}

namespace {

// Row work that a matrix stage can apply in its store: one output element
// at a time, no neighbour inside the row. Everything else (reductions,
// rotations, gate/up pair activations, block quantisers, gathers) waits for the whole row and runs as
// the next matrix stage's prologue.
bool store_local(const StageDecl& stage) {
    if (stage.reduce) return false;
    switch (stage.op) {
    case Op::elementwise:
    case Op::combine:
    case Op::store:
    case Op::clear:
        break;
    default:
        return false;
    }
    if (stage.form.empty()) return stage.op != Op::elementwise;
    const auto form = parse_form(stage.form);
    if (!form) return false;
    switch (*form) {
    case Form::clip_l2:
    case Form::norm_rms:
    case Form::norm_layer:
    case Form::norm_group:
    case Form::rope:
    case Form::rope_inverse:
    case Form::conv_tap:
    case Form::rotate_hadamard:
    case Form::act_silu_mul:
    case Form::act_swiglu_clamp:
    case Form::act_swiglu_softcap:
    case Form::act_gelu_tanh_mul:
    case Form::act_swiglu_oai:
    case Form::gate_sigmoid_mul:
    case Form::quant_a8g32:
    case Form::quant_a4had:
    case Form::quant_e4m3:
    case Form::quant_i8rot:
    case Form::store_a8g32:
    case Form::store_iu4prep:
    case Form::blocksum:
    case Form::mix_expand:
    case Form::finite_status:
    case Form::emit_argmax:
    case Form::emit_top2:
    case Form::emit_topn:
    case Form::emit_lse:
    case Form::xch_publish:
    case Form::xch_join:
    case Form::wait_host:
        return false;
    default:
        return true;
    }
}

}  // namespace

VisitCut plan_visit_cut(const LaunchPlan& plan) {
    validate_plan(plan);
    VisitCut cut;
    const auto n = static_cast<std::uint32_t>(plan.launches.size());
    std::vector<bool> waited(n, false);
    for (const auto& launch : plan.launches)
        for (const auto index : launch.wait_for)
            if (index < n) waited[index] = true;
    cut.today.reserve(n);
    std::vector<std::uint32_t> pending;
    std::optional<std::size_t> open;  // group still taking epilogues
    auto flush = [&] {
        for (const auto index : pending)
            cut.kept.push_back({index, CutKeep::no_anchor, plan.launches[index].layer});
        pending.clear();
    };
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& launch = plan.launches[i];
        cut.today.emplace_back(launch.layer, launch.kernels);
        const StageDecl* head = launch.stages.empty() ? nullptr : plan.instances[launch.stages.front()].decl;
        CutKeep keep = CutKeep::none;
        if (!head || launch.kernels == 0 || head->op == Op::copy || head->op == Op::upload ||
            head->op == Op::download)
            keep = CutKeep::transfer;
        else if (launch.stream != 0 || launch.sidecar || waited[i] || !launch.during.empty() ||
                 !launch.wait_for.empty())
            keep = CutKeep::side_stream;
        else if (!matrix_stage(head->op) && head->rows == Rows::cross_row)
            keep = CutKeep::cross_row;
        else if (!matrix_stage(head->op) && head->split != Split::none && head->split != Split::replicate)
            keep = CutKeep::split;
        if (keep != CutKeep::none) {
            // Nothing moves across a kept launch: launch order stays as today.
            flush();
            open.reset();
            cut.kept.push_back({i, keep, launch.layer});
            continue;
        }
        if (matrix_stage(head->op)) {
            cut.groups.push_back({i, std::move(pending), {}, {}, launch.layer});
            pending.clear();
            open = cut.groups.size() - 1U;
            continue;
        }
        const bool local = std::ranges::all_of(launch.stages, [&](std::uint32_t s) {
            return store_local(*plan.instances[s].decl);
        }) && std::ranges::all_of(launch.epilogue, [&](std::uint32_t s) {
            return store_local(*plan.instances[s].decl);
        }) && launch.prologue.empty();
        if (pending.empty() && local && open && cut.groups[*open].layer == launch.layer) {
            cut.groups[*open].epilogue.push_back(i);
            continue;
        }
        open.reset();
        pending.push_back(i);
    }
    flush();
    std::ranges::sort(cut.kept, {}, &CutKept::launch);
    std::vector<std::uint32_t> owner(n, graph::no_launch);
    for (std::uint32_t g = 0; g < cut.groups.size(); ++g) {
        const auto& group = cut.groups[g];
        owner[group.anchor] = g;
        for (const auto p : group.prologue) owner[p] = g;
        for (const auto e : group.epilogue) owner[e] = g;
    }
    for (std::uint32_t g = 0; g < cut.groups.size(); ++g) {
        auto& group = cut.groups[g];
        for (const auto p : group.prologue) {
            const auto& written = plan.launches[p].stages;
            bool outside = false;
            for (const auto s : written) {
                if (plan.instances[s].decl->op == Op::store) outside = true;  // cache rows always land
                const auto name = plan.instances[s].decl->out;
                if (name.empty()) continue;
                for (std::uint32_t j = p + 1U; j < n && !outside; ++j) {
                    bool rewritten = false;
                    for (const auto t : plan.launches[j].stages) {
                        const auto& reader = *plan.instances[t].decl;
                        if (owner[j] != g && std::ranges::find(reader.in, name) != std::end(reader.in)) outside = true;
                        if (reader.out == name) rewritten = true;
                    }
                    if (rewritten) break;
                }
            }
            if (outside) group.publish.push_back(p);
        }
    }
    return cut;
}

namespace {

std::uint32_t sum_kernels(const VisitCut& cut, std::optional<std::int32_t> layer, bool after) {
    std::uint32_t total = 0;
    if (!after) {
        for (const auto& [l, k] : cut.today)
            if (!layer || l == *layer) total += k;
        return total;
    }
    for (const auto& group : cut.groups)
        if (!layer || group.layer == *layer) ++total;
    for (const auto& kept : cut.kept)
        if (!layer || kept.layer == *layer) total += cut.today[kept.launch].second;
    return total;
}

}  // namespace

std::uint32_t VisitCut::kernels_before(std::int32_t layer) const { return sum_kernels(*this, layer, false); }
std::uint32_t VisitCut::kernels_after(std::int32_t layer) const { return sum_kernels(*this, layer, true); }
std::uint32_t VisitCut::kernels_before() const { return sum_kernels(*this, std::nullopt, false); }
std::uint32_t VisitCut::kernels_after() const { return sum_kernels(*this, std::nullopt, true); }

std::vector<std::uint32_t> cut_order(const VisitCut& cut) {
    std::vector<std::vector<std::uint32_t>> items;
    items.reserve(cut.groups.size() + cut.kept.size());
    for (const auto& group : cut.groups) {
        auto& item = items.emplace_back(group.prologue);
        item.push_back(group.anchor);
        item.insert(item.end(), group.epilogue.begin(), group.epilogue.end());
    }
    for (const auto& kept : cut.kept) items.push_back({kept.launch});
    std::ranges::sort(items, {}, [](const auto& item) { return item.front(); });
    std::vector<std::uint32_t> order;
    for (const auto& item : items) order.insert(order.end(), item.begin(), item.end());
    return order;
}

PersistentVisitPlan plan_persistent_visits(const VisitCut& cut, const PersistentVisitPolicy& policy) {
    PersistentVisitPlan result;
    if (!policy.enabled) return result.reason = "off", result;
    if (policy.arch != device::ArchMask::sm120) return result.reason = "cuda only", result;
    if (!(policy.launch_us > policy.barrier_us) || policy.barrier_us <= 0)
        return result.reason = "barrier not cheaper than launch", result;
    std::map<std::int32_t, PersistentVisit> visits;
    std::map<std::int32_t, bool> broken;
    for (const auto& kept : cut.kept)
        if (kept.layer >= 0) broken[kept.layer] = true;
    for (std::uint32_t g = 0; g < cut.groups.size(); ++g) {
        const auto layer = cut.groups[g].layer;
        if (layer < 0 || broken[layer]) continue;
        auto& visit = visits[layer];
        visit.layer = layer;
        visit.phases.push_back(g);
    }
    for (auto& [layer, visit] : visits) {
        if (visit.phases.size() < 2) continue;
        visit.barriers = static_cast<std::uint32_t>(visit.phases.size()) - 1U;
        result.saved_us += visit.barriers * (policy.launch_us - policy.barrier_us);
        result.visits.push_back(std::move(visit));
    }
    result.chosen = !result.visits.empty() && result.saved_us > 0;
    result.reason = result.chosen ? "launch cost above barrier cost" : "no visit without a kept launch";
    return result;
}

}  // namespace strix::exec
