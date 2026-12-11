#pragma once

#include "strix/env_flags.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_manifest.hpp"

#include <stdexcept>
#include <cstdint>
#include <memory>
#include <string>

namespace strix {

// Router geometry of a described model, bound from its generated constants (models/<id>.toml ->
// include/strix/model_data/<id>.hpp): hidden width, routed experts, experts per token.
struct RouterGeometry {
    std::uint32_t hidden = 0, experts = 0, top_k = 0;
};
namespace router_geometry {
template <class Hidden, class Experts, class TopK>
constexpr RouterGeometry bind(Hidden hidden, Experts experts, TopK top_k) {
    return {model::narrow<std::uint32_t>(hidden), model::narrow<std::uint32_t>(experts), model::narrow<std::uint32_t>(top_k)};
}
inline constexpr RouterGeometry qwen3_8_flash_next = bind(model_data::qwen3_8_flash_next::dims::hidden,
    model_data::qwen3_8_flash_next::moe::experts, model_data::qwen3_8_flash_next::moe::top_k);
inline constexpr RouterGeometry qwen4_35b_a3b = bind(model_data::qwen4_35b_a3b::dims::hidden,
    model_data::qwen4_35b_a3b::moe::experts, model_data::qwen4_35b_a3b::moe::top_k);
} // namespace router_geometry

// Kernel traits of the staged decode router forms (src/hip_moe_route_launcher.hip). These are tile shapes, not model
// dimensions: the staged rows kernel reads Steps chunks of staged_router_chunk features; the staged pair-logits kernel
// stages one activation row and the rows of staged_router_pair_experts experts in LDS, with staged_router_pair_threads
// threads loading float4 coefficients.
inline constexpr std::uint32_t staged_router_chunk = 128U;
inline constexpr std::uint32_t staged_router_pair_experts = 2U, staged_router_pair_threads = 256U;
inline constexpr std::uint32_t staged_router_f32_ggml_type = 0U;  // the bound weight format of the pair-logits form

// One admitted geometry of the staged decode router forms and its row-regime policy. pair_logits: the staged FP32
// pair-logits form (staged_moe_route_logits_kernel<Activation, hidden, experts>); one_row: the one-row staged rows form
// (Steps = hidden / staged_router_chunk, any expert count), one_row_opt_out: that admission is withdrawn by
// STRIX_ROUTER_STAGED_STEPS16=0; rows: the 2/4/8-row window forms and the MTP router forms on Steps. A form a geometry
// does not admit is declined (the caller keeps its generic form); admitting one instantiates new kernels, which needs
// their ISA readout and a GPU correctness cell. pair_logits_opt_in / rows_opt_in: that form is instantiated for the
// geometry but admitted only under its explicit runtime lever (StagedRouterOptIn, default off), so the default plan of
// every geometry stays the incumbent one.
struct StagedRouterGeometry {
    RouterGeometry geometry;
    bool pair_logits = false, one_row = false, one_row_opt_out = false, rows = false;
    bool pair_logits_opt_in = false, rows_opt_in = false;
    [[nodiscard]] constexpr std::uint32_t steps() const noexcept { return geometry.hidden / staged_router_chunk; }
};
// Qwen4-35B-A3B (H2048 E256): pair-logits <2048, 256> and the window / MTP rows forms on Steps 16 are opt-in
// (STRIX_ROUTER_STAGED_PAIR_OPTIN=1, STRIX_ROUTER_STAGED_ROWS_OPTIN=1); both keep the ascending fused chain of the
// parallel / lanes forms, and stay opt-in until their gfx1151 ISA readout and device identity cells are recorded.
inline constexpr StagedRouterGeometry staged_router_geometries[] = {
    {router_geometry::qwen3_8_flash_next, true, true, false, true},
    {router_geometry::qwen4_35b_a3b, true, true, true, true, true, true},
};
// Runtime admission of the opt-in staged forms: one explicit lever per form, both off by default. The launcher
// (decode, window and MTP routes) and the decode receipt read the same values, so CLI and server resolve them alike.
struct StagedRouterOptIn {
    bool pair_logits = false, rows = false;
};
inline StagedRouterOptIn staged_router_opt_in() {
    static const StagedRouterOptIn levers{envcfg::flag("STRIX_ROUTER_STAGED_PAIR_OPTIN", false),
        envcfg::flag("STRIX_ROUTER_STAGED_ROWS_OPTIN", false)};
    return levers;
}
namespace detail {
constexpr bool staged_router_geometry_instantiable(const StagedRouterGeometry& g) {
    return g.geometry.hidden != 0U && g.geometry.hidden % staged_router_chunk == 0U && g.geometry.experts != 0U &&
        (!g.pair_logits || (g.geometry.experts % staged_router_pair_experts == 0U &&
                            staged_router_pair_experts * g.geometry.hidden / 4U % staged_router_pair_threads == 0U)) &&
        (!g.rows || g.geometry.hidden % (2U * staged_router_chunk) == 0U);  // the rows regime has 256-feature chunk forms
}
// The forms dispatch on Steps (= hidden width), so each regime admits at most one geometry per width.
constexpr bool staged_router_widths_distinct(bool StagedRouterGeometry::*regime) {
    for (const auto& a : staged_router_geometries)
        for (const auto& b : staged_router_geometries)
            if (&a != &b && a.*regime && b.*regime && a.geometry.hidden == b.geometry.hidden) return false;
    return true;
}
} // namespace detail
static_assert([] {
    for (const auto& g : staged_router_geometries)
        if (!detail::staged_router_geometry_instantiable(g)) return false;
    return true;
}(), "a staged router geometry does not fit the staged kernel tiles");
static_assert(detail::staged_router_widths_distinct(&StagedRouterGeometry::pair_logits) &&
              detail::staged_router_widths_distinct(&StagedRouterGeometry::one_row) &&
              detail::staged_router_widths_distinct(&StagedRouterGeometry::rows));

constexpr bool staged_router_aligned(std::uintptr_t address) noexcept {
    return address != 0 && address % 16U == 0;
}

// This is a dispatch eligibility predicate, not numerical qualification.
// admit_opt_in: StagedRouterOptIn::pair_logits (also admits the pair_logits_opt_in geometries).
inline constexpr bool staged_router_pair_admitted(const StagedRouterGeometry& g, bool admit_opt_in) noexcept {
    return g.pair_logits && (!g.pair_logits_opt_in || admit_opt_in);
}
inline constexpr bool staged_router_logits_eligible(std::uint64_t hidden, std::uint64_t experts,
    std::uint32_t ggml_type, std::uintptr_t weight_address, bool admit_opt_in = false) noexcept {
    if (ggml_type != staged_router_f32_ggml_type || !staged_router_aligned(weight_address)) return false;
    for (const auto& g : staged_router_geometries)
        if (staged_router_pair_admitted(g, admit_opt_in) && g.geometry.hidden == hidden && g.geometry.experts == experts)
            return true;
    return false;
}
// LDS demand of the pair-logits form: one activation row and staged_router_pair_experts coefficient rows of floats. A
// geometry outside its admission keeps the largest admitted demand (the declared resource of the staged variant).
inline constexpr std::uint32_t staged_router_logits_lds_bytes(std::uint64_t hidden, std::uint64_t experts,
    bool admit_opt_in = false) noexcept {
    std::uint32_t largest = 0U;
    for (const auto& g : staged_router_geometries) {
        if (!staged_router_pair_admitted(g, admit_opt_in)) continue;
        const auto bytes = (1U + staged_router_pair_experts) * g.geometry.hidden * static_cast<std::uint32_t>(sizeof(float));
        if (g.geometry.hidden == hidden && g.geometry.experts == experts) return bytes;
        largest = bytes > largest ? bytes : largest;
    }
    return largest;
}
// One-row logits on the staged rows form (Steps chunks of 128 features; float4 F32 loaders or uint2 loaders of the
// registered BF16 copy of BF16-exact F32 weights): every expert keeps the ascending fused chain from feature zero,
// the order of the one-row parallel form, so the logits are bit-identical. Dispatch eligibility only: a one_row geometry
// without the opt-out.
inline constexpr bool staged_router_one_row_eligible(std::uint64_t hidden, std::uint64_t experts,
    std::uintptr_t hidden_address, std::uintptr_t weight_address) noexcept {
    if (experts == 0 || !staged_router_aligned(hidden_address) || !staged_router_aligned(weight_address)) return false;
    for (const auto& g : staged_router_geometries)
        if (g.one_row && !g.one_row_opt_out && g.geometry.hidden == hidden) return true;
    return false;
}
// Steps trait of that same staged one-row kernel (Steps = hidden / 128; the chain order does not depend on Steps). An
// opt-out geometry (Qwen4-35B-A3B) is admitted by default; admit_opt_out = false (STRIX_ROUTER_STAGED_STEPS16=0)
// withdraws it (q4_run2 receipt: decode ids equal x4). 0 = not eligible, the caller keeps its form.
inline constexpr std::uint32_t staged_router_one_row_steps(std::uint64_t hidden, std::uint64_t experts,
    std::uintptr_t hidden_address, std::uintptr_t weight_address, bool admit_opt_out) noexcept {
    if (experts == 0 || !staged_router_aligned(hidden_address) || !staged_router_aligned(weight_address)) return 0U;
    for (const auto& g : staged_router_geometries)
        if (g.one_row && (!g.one_row_opt_out || admit_opt_out) && g.geometry.hidden == hidden) return g.steps();
    return 0U;
}
// Steps of the 2/4/8-row window and MTP staged router forms: a rows geometry of this hidden width, else 0 (the caller
// keeps its lanes / parallel form). admit_opt_in: StagedRouterOptIn::rows (also admits the rows_opt_in geometries).
inline constexpr std::uint32_t staged_router_rows_steps(std::uint64_t hidden, bool admit_opt_in = false) noexcept {
    for (const auto& g : staged_router_geometries)
        if (g.rows && (!g.rows_opt_in || admit_opt_in) && g.geometry.hidden == hidden) return g.steps();
    return 0U;
}
// Decode receipt value of the staged pair-logits admission: the bound format, every admitted geometry (H<hidden>-E<experts>,
// joined by '+'), the weight alignment and the fallback. Without the opt-in lever it reads exactly as the receipt of the
// incumbent mode ("runtime-F32-H2560-E512-weight16B-otherwise-original-logits").
inline std::string staged_router_logits_admission(bool admit_opt_in) {
    std::string out = "runtime-F32-";
    bool first = true;
    for (const auto& g : staged_router_geometries) {
        if (!staged_router_pair_admitted(g, admit_opt_in)) continue;
        if (!first) out += '+';
        out += "H" + std::to_string(g.geometry.hidden) + "-E" + std::to_string(g.geometry.experts);
        first = false;
    }
    return out + "-weight16B-otherwise-original-logits";
}

inline void validate_wave_router_selection_contract(
    std::uint64_t experts, std::uint64_t top_k, bool parallel, bool ranked) {
    if (!parallel || ranked || experts == 0 || experts > 512 ||
        top_k == 0 || top_k > 32 || top_k > experts)
        throw std::invalid_argument("wave router requires parallel E<=512, K<=32 and excludes ranked mode");
}

// Raw GGUF metadata is available at intake, unlike the shape-only ModelContract.
inline void validate_wave_router_model_inputs(const gguf::FileInfo& info) {
    for (const auto& entry : info.metadata)
        if (entry.key.ends_with(".expert_group_count") || entry.key.ends_with(".expert_group_used_count"))
            throw std::invalid_argument("wave router does not support expert groups");
    for (const auto& tensor : info.tensors)
        if (tensor.name.find(".exp_probs_b") != std::string::npos)
            throw std::invalid_argument("wave router does not support expert selection bias");
}

inline void validate_wave_router_manifest(const ModelManifest& manifest) {
    for (const auto& tensor : manifest.tensors)
        if (tensor.name.find(".exp_probs_b") != std::string::npos)
            throw std::invalid_argument("wave router does not support expert selection bias");
}

// A private deep copy gives dispatch a real immutable owner, rather than a
// cache keyed by a caller-controlled layout ID on a mutable manifest. Preflight
// validates the complete names/layout once; dispatch only compares pointers.
class WaveRouterManifestAdmission final {
public:
    [[nodiscard]] static std::shared_ptr<const WaveRouterManifestAdmission> create(const ModelManifest& manifest) {
        validate_wave_router_manifest(manifest);
        if (manifest.layout_identity == 0 || model_manifest_layout_identity(manifest) != manifest.layout_identity)
            throw std::invalid_argument("wave router manifest layout hash does not match its actual contents");
        return std::shared_ptr<const WaveRouterManifestAdmission>(new WaveRouterManifestAdmission(manifest));
    }
    [[nodiscard]] const ModelManifest& manifest() const noexcept { return manifest_; }
private:
    explicit WaveRouterManifestAdmission(const ModelManifest& manifest) : manifest_(manifest) {}
    const ModelManifest manifest_;
};

} // namespace strix
