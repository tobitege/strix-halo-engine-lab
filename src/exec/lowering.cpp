#include "strix/exec/lowering.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <tuple>
#include <utility>

namespace strix::exec {
namespace {

using graph::Format;
using graph::Op;

constexpr std::pair<std::string_view, Op> op_names[] = {
    {"linear", Op::linear}, {"attend", Op::attend}, {"select", Op::select}, {"route", Op::route},
    {"combine", Op::combine}, {"norm", Op::norm}, {"mix", Op::mix}, {"inject", Op::inject}, {"head", Op::head},
    {"elementwise", Op::elementwise}, {"store", Op::store}, {"copy", Op::copy}, {"clear", Op::clear},
    {"upload", Op::upload}, {"download", Op::download}, {"gather", Op::gather}, {"argmax", Op::argmax}};

std::string_view op_name(Op op) noexcept {
    for (const auto& [name, value] : op_names) if (value == op) return name;
    return "?";
}

std::string_view format_name(Format f) noexcept {
    switch (f) {
    case Format::none: return "none";
    case Format::f32: return "f32";
    case Format::f16: return "f16";
    case Format::bf16: return "bf16";
    case Format::q8_0: return "q8_0";
    case Format::q4_k: return "q4_k";
    case Format::q6_k: return "q6_k";
    case Format::iu4: return "iu4";
    case Format::nvfp4: return "nvfp4";
    case Format::mxfp8: return "mxfp8";
    default: break;
    }
    return "?";
}

bool native(Op op) noexcept { return op == Op::copy || op == Op::clear || op == Op::upload || op == Op::download; }

// HIP rows spelled differently from the declaration key. The R1 microscaled down projection writes the weighted
// expert merge in the same call, so its catalogue row is the combine; weightless declarations of norm / mix forms
// whose row carries its gain format name that format.
constexpr LowerRule hip_rules[] = {
    {Op::linear, "microscaled.packed_down_combine.k8", Format::nvfp4, Op::combine,
     "microscaled.packed_down_combine.k8", {"nvidia.nvfp4", 1U}},
    {Op::linear, "microscaled.packed_down_combine.k8", Format::mxfp8, Op::combine,
     "microscaled.packed_down_combine.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}},
    {Op::norm, "rms", Format::none, Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}},
    {Op::mix, "residual_bank", Format::none, Op::mix, "residual_bank", {"plain.f32", 1U}},
    {Op::linear, "", Format::bf16, Op::linear, "rows.fma_bf16", {"plain.bf16", 1U}},
    {Op::linear, "", Format::f32, Op::linear, "rows.column", {"plain.f32", 1U}},
    {Op::linear, "", Format::q8_0, Op::linear, "rows", {"gguf.q8_0", 1U}},
    {Op::gather, "", Format::bf16, Op::gather, "embedding", {"plain.bf16", 1U}},
    {Op::argmax, "", Format::none, Op::argmax, "greedy", {"", 0U}},
};

struct Target {
    Op op;
    FormId form;
    weight::FormatId weight;
};

Target target(Backend backend, Op op, std::string_view form, Format format) {
    for (const auto& r : lowering_rules(backend))
        if (r.op == op && r.form == form && r.format == format) return {r.catalogue_op, r.catalogue_form, r.weight};
    return {op, form, format_id(format)};
}

const KernelEntry* find(Backend backend, device::ArchMask arch, const Target& t, RowsClass rows, KernelKey& key) {
    const auto& catalog = Catalog::builtin(backend);
    for (const auto act : {OperandClass::f32_fma, OperandClass::bf16_mma, OperandClass::f16_mma, OperandClass::fp8_mma,
                           OperandClass::i8_dp4a}) {
        key = KernelKey{t.op, t.form, t.weight, act, rows};
        if (const auto found = catalog.find(key, arch); !found.empty()) return found.front();
    }
    key = KernelKey{t.op, t.form, t.weight, OperandClass::f32_fma, rows};
    return nullptr;
}

} // namespace

std::span<const LowerRule> lowering_rules(Backend backend) noexcept {
    if (backend == Backend::hip) return hip_rules;
    return {};
}

weight::FormatId format_id(Format f) noexcept {
    switch (f) {
    case Format::none: return {"", 0U};
    case Format::f32: return {"plain.f32", 1U};
    case Format::f16: return {"plain.f16", 1U};
    case Format::bf16: return {"plain.bf16", 1U};
    case Format::q8_0: return {"gguf.q8_0", 1U};
    case Format::q4_k: return {"gguf.q4_k", 1U};
    case Format::q6_k: return {"gguf.q6_k", 1U};
    case Format::iu4: return {"gguf.iu4_g64.strix", 1U};
    case Format::nvfp4: return {"nvidia.nvfp4", 1U};
    case Format::mxfp8: return {"block.mxfp8.e4m3-e8m0.g32", 1U};
    default: break;
    }
    return {"", 0U};
}

Lowering lower(const graph::ModelDecl& model, Backend backend, device::ArchMask arch, RowsClass rows) {
    Lowering out;
    for (const auto& g : model.graphs()) {
        std::set<std::pair<const graph::StageDecl*, Format>> seen;
        std::vector<std::uint32_t> slots{0U};
        if (g.stages.select_after) slots.push_back(g.stages.select_after);
        if (g.stages.group) slots.push_back(g.stages.group - 1U);
        for (const auto slot : slots) {
            for (const auto& instance : graph::instances(g.stages, slot)) {
                const auto& s = *instance.decl;
                if (!seen.emplace(&s, instance.format).second) continue;
                LoweredStage row;
                row.graph = g.id;
                row.stage = std::string(s.id);
                row.layer = instance.layer;
                row.op = s.op;
                row.form = std::string(s.entry.empty() ? s.form : s.entry);
                row.format = instance.format;
                if (native(s.op)) {
                    row.kind = LowerKind::native;
                } else if (s.kernels == 0U) {
                    row.kind = LowerKind::fused;
                } else {
                    row.entry = find(backend, arch, target(backend, s.op, row.form, row.format), rows, row.key);
                    if (!row.entry)
                        out.missing.push_back(g.id + "/" + row.stage + " " + std::string(op_name(s.op)) + ":" + row.form +
                                              "/" + std::string(format_name(row.format)));
                }
                out.stages.push_back(std::move(row));
            }
        }
    }
    return out;
}

} // namespace strix::exec
