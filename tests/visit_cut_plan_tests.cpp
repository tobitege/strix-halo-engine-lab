// Visit cut (second attachment rule): launch counts per visit and a CPU
// reference that runs the cut tiled, with prologues recomputed per tile,
// against the incumbent launch order, bit for bit.
#include "exec/row_epilogue_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strix::exec;
namespace graph = strix::graph;
namespace device = strix::device;
using graph::Op;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

constexpr std::size_t W = 8;

// One decode visit of a MoE trunk layer, declared at stage granularity
// (the incumbent issues one launch per stage).
constexpr std::array layer{
    graph::StageDecl{.id = "norm1", .op = Op::norm, .form = "norm.rms", .entry = "norm-v1", .site = "attn",
                     .in = {"x"}, .out = "h", .reduce = true},
    graph::StageDecl{.id = "q", .op = Op::linear, .entry = "lin-v1", .site = "attn", .in = {"h"}, .out = "q",
                     .operand = graph::weights("wq", W, W)},
    graph::StageDecl{.id = "k", .op = Op::linear, .entry = "lin-v1", .site = "attn", .in = {"h"}, .out = "k",
                     .operand = graph::weights("wk", W, W)},
    graph::StageDecl{.id = "v", .op = Op::linear, .entry = "lin-v1", .site = "attn", .in = {"h"}, .out = "v",
                     .operand = graph::weights("wv", W, W)},
    graph::StageDecl{.id = "rope", .op = Op::elementwise, .form = "rope", .entry = "rope-v1", .site = "attn",
                     .in = {"k"}, .out = "kr"},
    graph::StageDecl{.id = "kvstore", .op = Op::store, .form = "kv.append", .entry = "kv-v1", .site = "attn",
                     .in = {"kr"}, .out = "cache"},
    graph::StageDecl{.id = "attend", .op = Op::attend, .entry = "att-v1", .site = "attn", .in = {"q", "cache", "v"},
                     .out = "o", .operand = graph::keys(1, W, 1)},
    graph::StageDecl{.id = "wo", .op = Op::linear, .entry = "lin-v1", .site = "attn", .in = {"o"}, .out = "ao",
                     .operand = graph::weights("wo", W, W)},
    graph::StageDecl{.id = "resid1", .op = Op::combine, .form = "residual.add", .entry = "add-v1", .site = "attn",
                     .in = {"ao", "x"}, .out = "x1"},
    graph::StageDecl{.id = "norm2", .op = Op::norm, .form = "norm.rms", .entry = "norm-v1", .site = "ffn",
                     .in = {"x1"}, .out = "h2", .reduce = true},
    graph::StageDecl{.id = "router", .op = Op::linear, .entry = "lin-v1", .site = "ffn", .in = {"h2"},
                     .out = "logits", .operand = graph::weights("wr", W, W)},
    graph::StageDecl{.id = "route", .op = Op::route, .entry = "topk-v1", .site = "ffn", .in = {"logits"},
                     .out = "gate", .reduce = true},
    graph::StageDecl{.id = "gateup", .op = Op::linear, .entry = "lin-v1", .site = "ffn", .in = {"h2"}, .out = "gu",
                     .operand = graph::weights("wgu", 2 * W, W)},
    graph::StageDecl{.id = "act", .op = Op::elementwise, .form = "act.silu_mul", .entry = "act-v1", .site = "ffn",
                     .in = {"gu"}, .out = "a"},
    graph::StageDecl{.id = "down", .op = Op::linear, .entry = "lin-v1", .site = "ffn", .in = {"a"}, .out = "d",
                     .operand = graph::weights("wd", W, W)},
    graph::StageDecl{.id = "scale", .op = Op::combine, .form = "route.weight_mul", .entry = "mul-v1", .site = "ffn",
                     .in = {"d", "gate"}, .out = "ds"},
    graph::StageDecl{.id = "resid2", .op = Op::combine, .form = "residual.add.round_bf16", .entry = "add-v1",
                     .site = "ffn", .in = {"ds", "x1"}, .out = "x"},
};
constexpr std::array before{
    graph::StageDecl{.id = "embed", .op = Op::gather, .entry = "gather-v1", .site = "edge", .out = "x"},
};
constexpr std::array after{
    graph::StageDecl{.id = "normf", .op = Op::norm, .form = "norm.rms", .entry = "norm-v1", .site = "edge",
                     .in = {"x"}, .out = "hf", .reduce = true},
    graph::StageDecl{.id = "head", .op = Op::head, .entry = "head-v1", .site = "edge", .in = {"hf"},
                     .out = "logits_out", .operand = graph::weights("wh", W, W)},
    graph::StageDecl{.id = "pick", .op = Op::argmax, .entry = "pick-v1", .site = "edge", .in = {"logits_out"},
                     .out = "token", .reduce = true},
};
constexpr std::uint32_t layers = 3;

graph::StageGraph model() {
    return {.before = before, .layer = layer, .after = after, .layers = std::vector<graph::Traits>(layers)};
}

// ---- CPU reference: one function per stage, same element order in every placement.
using Env = std::map<std::string, std::vector<float>>;

float weight(const std::string& name, std::size_t r, std::size_t c, std::int32_t visit) {
    const auto seed = static_cast<std::uint32_t>(std::hash<std::string>{}(name)) ^
                      static_cast<std::uint32_t>(r * 131U + c * 17U + static_cast<std::size_t>(visit + 2) * 7919U);
    return static_cast<float>(static_cast<std::int32_t>(seed * 2654435761U >> 20U) % 997 - 498) / 1024.0F;
}

// Compute rows [r0, r1) of the stage output (row work ignores the range: it is
// recomputed or applied in full, then only the tile's rows are published).
void run(const graph::StageDecl& s, std::int32_t visit, Env& env, std::size_t r0, std::size_t r1) {
    const std::string id{s.id};
    auto& out = env[std::string(s.out)];
    auto in = [&](int i) -> const std::vector<float>& { return env.at(std::string(s.in[i])); };
    if (id == "embed") {
        out.resize(W);
        for (std::size_t i = 0; i < W; ++i) out[i] = static_cast<float>(i) * 0.37F - 1.1F;
    } else if (s.op == Op::norm) {
        const auto& x = in(0);
        float ss = 0;
        for (const float v : x) ss = std::fma(v, v, ss);
        const float r = 1.0F / std::sqrt(ss / static_cast<float>(x.size()) + 1e-6F);
        out.resize(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * r;
    } else if (s.op == Op::linear || s.op == Op::head) {
        const auto& x = in(0);
        out.resize(s.operand.rows);
        for (std::size_t r = r0; r < std::min<std::size_t>(r1, s.operand.rows); ++r) {
            float acc = 0;
            for (std::size_t c = 0; c < x.size(); ++c) acc = std::fma(weight(std::string(s.operand.tensor), r, c, visit), x[c], acc);
            out[r] = acc;
        }
    } else if (id == "rope") {
        const auto& k = in(0);
        out.resize(W);
        const float cs = std::cos(0.3F * static_cast<float>(visit + 1)), sn = std::sin(0.3F * static_cast<float>(visit + 1));
        for (std::size_t i = 0; i < W / 2; ++i) {
            out[i] = k[i] * cs - k[i + W / 2] * sn;
            out[i + W / 2] = k[i] * sn + k[i + W / 2] * cs;
        }
    } else if (id == "kvstore") {
        out = in(0);
    } else if (s.op == Op::attend) {
        const auto& q = in(0);
        const auto& kc = in(1);
        const auto& v = in(2);
        float dot = 0;
        for (std::size_t i = 0; i < W; ++i) dot = std::fma(q[i], kc[i], dot);
        const float p = 1.0F / (1.0F + std::exp(-dot));
        out.resize(W);
        for (std::size_t r = r0; r < std::min(r1, W); ++r) out[r] = p * v[r];
    } else if (id == "route") {
        const auto& l = in(0);
        float best = l[0];
        for (const float v : l) best = std::max(best, v);
        out = {1.0F / (1.0F + std::exp(-best))};
    } else if (id == "act") {
        const auto& g = in(0);
        out.resize(W);
        for (std::size_t i = 0; i < W; ++i) out[i] = g[i] / (1.0F + std::exp(-g[i])) * g[i + W];
    } else if (id == "scale") {
        const auto& d = in(0);
        const float g = in(1)[0];
        out.resize(W);
        for (std::size_t i = 0; i < W; ++i) out[i] = d[i] * g;
    } else if (id == "resid1" || id == "resid2") {
        const auto a = in(0);
        const auto b = in(1);
        out.resize(W);
        for (std::size_t i = 0; i < W; ++i) {
            out[i] = a[i] + b[i];
            if (id == "resid2") {
                auto bits = std::bit_cast<std::uint32_t>(out[i]);
                bits += 0x7FFFU + ((bits >> 16U) & 1U);
                out[i] = std::bit_cast<float>(bits & 0xFFFF0000U);
            }
        }
    } else if (id == "pick") {
        const auto& l = in(0);
        out = {static_cast<float>(std::distance(l.begin(), std::max_element(l.begin(), l.end())))};
    } else {
        throw std::runtime_error("unknown reference stage " + id);
    }
}

std::vector<std::uint32_t> bits(const Env& env) {
    std::vector<std::uint32_t> result;
    for (const auto& [name, values] : env)
        for (const float v : values) result.push_back(std::bit_cast<std::uint32_t>(v));
    return result;
}

const graph::Instance& head_of(const graph::LaunchPlan& plan, std::uint32_t launch) {
    return plan.instances[plan.launches[launch].stages.front()];
}

void apply_full(const graph::LaunchPlan& plan, std::uint32_t launch, Env& env) {
    for (const auto s : plan.launches[launch].stages)
        run(*plan.instances[s].decl, plan.instances[s].layer, env, 0, SIZE_MAX);
}

Env incumbent(const graph::LaunchPlan& plan) {
    Env env;
    for (std::uint32_t i = 0; i < plan.launches.size(); ++i) apply_full(plan, i, env);
    return env;
}

// The cut as a fused body runs it: every tile owns rows of the matrix
// output, recomputes the prologue privately, and applies the epilogue to
// its rows; only the tile's rows (and row-wide prologue results) publish.
Env fused(const graph::LaunchPlan& plan, const VisitCut& cut, std::size_t tile) {
    Env env;
    std::size_t next_group = 0, next_kept = 0;
    for (const auto first : cut_order(cut)) {
        if (next_kept < cut.kept.size() && cut.kept[next_kept].launch == first) {
            apply_full(plan, first, env);
            ++next_kept;
            continue;
        }
        const auto& group = cut.groups[next_group];
        if ((group.prologue.empty() ? group.anchor : group.prologue.front()) != first) continue;
        ++next_group;
        const auto& anchor = head_of(plan, group.anchor);
        const std::size_t rows = anchor.decl->op == Op::attend ? W : anchor.decl->operand.rows;
        Env published = env;
        for (std::size_t r0 = 0; r0 < rows; r0 += tile) {
            Env local = env;
            for (const auto p : group.prologue) apply_full(plan, p, local);
            run(*anchor.decl, anchor.layer, local, r0, r0 + tile);
            for (const auto e : group.epilogue) apply_full(plan, e, local);
            auto publish = [&](std::string_view name, bool by_rows) {
                auto& dst = published[std::string(name)];
                const auto& src = local.at(std::string(name));
                dst.resize(src.size());
                for (std::size_t r = 0; r < src.size(); ++r)
                    if (!by_rows || (r >= r0 && r < r0 + tile)) dst[r] = src[r];
            };
            for (const auto p : group.publish) publish(head_of(plan, p).decl->out, false);
            publish(anchor.decl->out, true);
            for (const auto e : group.epilogue) publish(head_of(plan, e).decl->out, true);
        }
        env = std::move(published);
    }
    require(next_group == cut.groups.size() && next_kept == cut.kept.size(), "cut replay skipped a launch");
    return env;
}

void check_counts() {
    const auto g = model();
    const auto plan = graph::launch_plan(g, 0, 1, graph::FusionPolicy{});
    const auto cut = plan_visit_cut(plan);
    // Matrix stages per visit: q, k, v, attend, wo, router, gateup, down.
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(layers); ++l) {
        require(cut.kernels_before(l) == layer.size(), "incumbent visit launch count changed");
        require(cut.kernels_after(l) == 8, "visit launches differ from its matrix stages");
    }
    // before/after: embed joins q of visit 0 as prologue; normf + head; pick keeps its launch.
    require(cut.kernels_before(-1) == 4 && cut.kernels_after(-1) == 2, "edge launch count");
    require(cut.kept.size() == 1 && head_of(plan, cut.kept[0].launch).decl->id == "pick" &&
            cut.kept[0].reason == CutKeep::no_anchor, "only the final pick keeps a launch");
    std::vector<std::uint32_t> identity(plan.launches.size());
    std::iota(identity.begin(), identity.end(), 0U);
    require(cut_order(cut) == identity, "cut changed the launch order");
    // Placement: rope + kv.append wait for the whole row (prologue of attend);
    // the pair activation is the prologue of down; scale and resid2 are
    // down's epilogue; resid1 is the epilogue of wo.
    const auto find = [&](std::string_view id) {
        for (const auto& group : cut.groups)
            if (head_of(plan, group.anchor).decl->id == id && group.layer == 0) return group;
        throw std::runtime_error("anchor missing");
    };
    const auto ids = [&](const std::vector<std::uint32_t>& launches) {
        std::vector<std::string_view> r;
        for (const auto l : launches) r.push_back(head_of(plan, l).decl->id);
        return r;
    };
    require(ids(find("attend").prologue) == std::vector<std::string_view>{"rope", "kvstore"}, "attend prologue");
    require(ids(find("wo").epilogue) == std::vector<std::string_view>{"resid1"}, "wo epilogue");
    require(ids(find("router").prologue) == std::vector<std::string_view>{"norm2"}, "router prologue");
    require(ids(find("gateup").prologue) == std::vector<std::string_view>{"route"}, "gateup prologue");
    require(ids(find("down").prologue) == std::vector<std::string_view>{"act"}, "down prologue");
    require(ids(find("down").epilogue) == std::vector<std::string_view>{"scale", "resid2"}, "down epilogue");
    require(ids(find("q").publish) == std::vector<std::string_view>{"embed", "norm1"} &&
            ids(find("router").publish) == std::vector<std::string_view>{"norm2"} &&
            ids(find("gateup").publish) == std::vector<std::string_view>{"route"} &&
            ids(find("attend").publish) == std::vector<std::string_view>{"kvstore"}, "prologue publish set");
    std::cout << "PASS visit cut: " << cut.kernels_before() << " -> " << cut.kernels_after()
              << " launches, 17 -> 8 per visit\n";
}

void check_reference() {
    const auto g = model();
    const auto plan = graph::launch_plan(g, 0, 1, graph::FusionPolicy{});
    const auto cut = plan_visit_cut(plan);
    const auto want = incumbent(plan);
    for (const std::size_t tile : {1U, 3U, 4U, 8U}) {
        auto got = fused(plan, cut, tile);
        require(got.contains("token") && got.contains("x") && got.contains("cache"), "fused cut lost an output");
        Env same;
        for (const auto& [name, values] : got) same[name] = want.at(name);  // private prologue values stay private
        require(bits(got) == bits(same), "fused cut changed bits");
    }
    std::cout << "PASS visit cut CPU reference bit-exact (tiles 1, 3, 4, 8)\n";
}

void check_kept() {
    // A device copy keeps its launch; nothing moves across it.
    auto stages = layer;
    stages[4].op = Op::copy;  // rope slot becomes a transfer
    stages[4].form = {};
    const graph::StageGraph g{.before = before, .layer = stages, .after = after,
                              .layers = std::vector<graph::Traits>(layers)};
    const auto plan = graph::launch_plan(g, 0, 1, graph::FusionPolicy{});
    const auto cut = plan_visit_cut(plan);
    require(head_of(plan, cut.kept.front().launch).decl->id == "rope" &&
            cut.kept.front().reason == CutKeep::transfer, "transfer kept");
    std::vector<std::uint32_t> identity(plan.launches.size());
    std::iota(identity.begin(), identity.end(), 0U);
    require(cut_order(cut) == identity, "kept launch reordered");
    require(!plan_persistent_visits(cut, {true, device::ArchMask::sm120, 9.0, 1.0}).chosen,
            "a visit with a transfer is not persistent");
    std::cout << "PASS visit cut keeps transfers in place\n";
}

void check_persistent() {
    const auto g = model();
    const auto cut = plan_visit_cut(graph::launch_plan(g, 0, 1, graph::FusionPolicy{}));
    require(!plan_persistent_visits(cut, {}).chosen, "persistent visit must default off");
    require(!plan_persistent_visits(cut, {true, device::ArchMask::gfx1151, 2.0, 1.0}).chosen, "never on gfx1151");
    require(!plan_persistent_visits(cut, {true, device::ArchMask::sm120, 1.0, 1.5}).chosen, "barrier above launch");
    const auto p = plan_persistent_visits(cut, {true, device::ArchMask::sm120, 9.0, 1.0});
    require(p.chosen && p.visits.size() == layers && p.visits[0].phases.size() == 8 && p.visits[0].barriers == 7 &&
            p.saved_us == layers * 7 * 8.0, "persistent visit phases");
    std::cout << "PASS persistent visit plan (CUDA only, measured gate)\n";
}

}  // namespace

int main() {
    try {
        check_counts();
        check_reference();
        check_kept();
        check_persistent();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
