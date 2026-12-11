#pragma once
// Public constants of the integer W4A4 grouped expert class of GGUF banks (Body::grouped_iu4a4 of the shared expert GEMM
// table): its forms, identities, geometries, the policy recipe and the size of its weight images. SDK-free and free of
// core headers, so resolvers and manifest admission can read it. Two bodies, one selection:
//   rot           the rotated class of core/iu4a4_rot.hpp on the grouped trait of core/iu4a4_dense.hpp (the body Inkling2
//                 and ERNIE already run): H128 rotation, activation groups of 32 inputs with integer relative scales,
//                 one FP32 weight step per 128 inputs (contract and CSR binding: moe_core/grouped_iu4a4_csr.hpp);
//   h128 / plain  FP32 scales per 64 inputs on the tiled core chain (contract: src/moe_core/grouped_iu4_g64.hpp).
#include "strix/lowprec/a4_policy.hpp"
#include "strix/moe/expert_gemm_override.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::moe_core::grouped_iu4_g64 {

using Activation = expert_gemm::W4a4Activation;
inline constexpr unsigned kGroup = 64U, kBlock = 128U, kRotGroup = 32U;
using Arm = expert_gemm::W4a4Arm;
inline constexpr std::string_view kIdentityH128 = "grouped-iu4a4-g64-h128-v1", kIdentityPlain = "grouped-iu4a4-g64-plain-v1";
// The rotated class: v1 = amax weight image, v2 = mse_clip (core/iu4a4_rot.hpp WeightRule), activations as v1.
inline constexpr std::string_view kIdentityRotAmax = "grouped-iu4a4-rot-v1", kIdentityRotMse = "grouped-iu4a4-rot-v2";
[[nodiscard]] constexpr std::string_view identity(Activation a,
                                                  lowprec::a4::WeightRule rule = lowprec::a4::WeightRule::amax) noexcept {
    return a == Activation::plain ? kIdentityPlain : a == Activation::h128 ? kIdentityH128 :
           rule == lowprec::a4::WeightRule::mse_clip ? kIdentityRotMse : kIdentityRotAmax;
}
[[nodiscard]] constexpr std::string_view word(Activation a) noexcept {
    return a == Activation::plain ? "plain" : a == Activation::rot ? "rot" : "h128";
}
[[nodiscard]] constexpr std::string_view word(Arm a) noexcept { return a == Arm::p2 ? "p2" : a == Arm::p3 ? "p3" : "p1"; }
[[nodiscard]] constexpr unsigned group(Activation a) noexcept { return a == Activation::rot ? kRotGroup : kGroup; }

// What the body takes from a model's W4A4 policy (strix/lowprec/a4_policy.hpp, moe-a4-policy-v1):
//   rotation  128 with group 32 -> rot, 128 with group 64 -> h128, 0 -> plain (one form for both projections; an explicit
//             STRIX_MOE_W4A4_ACT replaces it); rotation 32 / 64 or projections that differ are outside the class;
//   group     32 is the rot form's, 64 the chain forms'; group 16, or 32 without rotation, is not honoured (group_differs:
//             effective() says what runs);
//   weight    amax -> the full range rule, mse_clip -> the clip search of the form (per 128-input block for rot, per
//             64-input group for the chain forms);
//   a8_layers per layer and projection, see layer_mode;
//   smooth    down calibrated (or arm p3): lowprec::a4::fold_down_smoothing at load, any form. gate_up calibrated:
//             fold_gate_up_smoothing at load plus the 1 / s multiply of the token prologue, rot form only (the chain
//             forms decline such a policy). Both need the calibration moments (STRIX_MOE_W4A4_SMOOTH).
struct Recipe {
    Activation activation{};
    lowprec::a4::WeightRule weight{};
    bool ok = false;             // the class can run this policy
    bool group_differs = false;  // the policy asks for another group than the form runs
    bool smooth_gate_up = false, smooth_down = false;
};
[[nodiscard]] constexpr Recipe recipe(const lowprec::a4::Policy& policy, bool activation_given, Activation given,
                                      Arm arm = Arm::p1) noexcept {
    Recipe r{};
    const auto& g = policy.gate_up;
    const auto& d = policy.down;
    r.weight = g.weight;
    r.activation = activation_given ? given :
        g.rotation == 0U ? Activation::plain : g.group == kRotGroup ? Activation::rot : Activation::h128;
    r.group_differs = g.group != group(r.activation) || d.group != group(r.activation);
    r.smooth_gate_up = g.smooth == lowprec::a4::Smooth::calibrated;
    // Arm p2 keeps the down on its incumbent kernel: nothing reads a smoothed down image, so the up rows stay as stored.
    r.smooth_down = arm != Arm::p2 && (arm == Arm::p3 || d.smooth == lowprec::a4::Smooth::calibrated);
    r.ok = g.weight == d.weight && (!r.smooth_gate_up || r.activation == Activation::rot) &&
           (activation_given || (g.rotation == d.rotation && g.group == d.group && (g.rotation == 0U || g.rotation == 128U)));
    return r;
}
// The projection policy that actually runs (identity word through lowprec::a4::identity).
[[nodiscard]] constexpr lowprec::a4::ProjectionPolicy effective(
    const Recipe& r, lowprec::a4::Projection p = lowprec::a4::Projection::gate_up) noexcept {
    const bool smooth = p == lowprec::a4::Projection::down ? r.smooth_down : r.smooth_gate_up;
    return {static_cast<std::uint16_t>(r.activation == Activation::plain ? 0U : 128U),
            static_cast<std::uint16_t>(group(r.activation)), r.weight,
            smooth ? lowprec::a4::Smooth::calibrated : lowprec::a4::Smooth::off};
}
// none: the layer keeps its incumbent kernels; gate_up: gate / up at A4, down on the incumbent kernel; full: both at A4.
enum class LayerMode : std::uint8_t { none, gate_up, full };
[[nodiscard]] constexpr LayerMode layer_mode(const lowprec::a4::Policy& policy, std::uint32_t layer, Arm arm) noexcept {
    using lowprec::a4::ActClass;
    using lowprec::a4::Projection;
    if (policy.act_class(layer, Projection::gate_up) != ActClass::a4) return LayerMode::none;
    return arm != Arm::p2 && policy.act_class(layer, Projection::down) == ActClass::a4 ? LayerMode::full : LayerMode::gate_up;
}

// Geometries the HIP bodies are bound for (hidden, intermediate): a compile-time list because the chain binding carries
// both widths as constants. A model outside it keeps its incumbent kernels.
struct Geometry { unsigned hidden, intermediate; };
inline constexpr Geometry kGeometries[] = {{2048U, 512U}, {2560U, 640U}};
[[nodiscard]] constexpr bool supported(unsigned hidden, unsigned intermediate) noexcept {
    for (const auto g : kGeometries)
        if (g.hidden == hidden && g.intermediate == intermediate) return true;
    return false;
}
// Shapes of the rot form (core/iu4a4_rot.hpp dense_shape and the row quantiser of the binding, enqueue_quantise_rows on
// its incumbent CTA schedule: one CTA per row up to 24,576 inputs): both widths a multiple of 128. The 3,072 of the
// wave-row schedule does not apply (the binding never selects it), so the wide experts (GLM 4096, MiniMax 6144, DS41
// 5120, ERNIE 4096) are in the class.
inline constexpr unsigned kRotMaxWidth = 24576U;
[[nodiscard]] constexpr bool rot_shape(unsigned hidden, unsigned intermediate) noexcept {
    return hidden % kBlock == 0U && intermediate % kBlock == 0U && hidden <= kRotMaxWidth && intermediate <= kRotMaxWidth;
}
// Image of one matrix (K inputs, N outputs) of one expert, chain forms: nibbles then, separately, FP16 scale bits
// [N][K / 64].
[[nodiscard]] constexpr std::size_t code_bytes(unsigned k, unsigned n) noexcept { return std::size_t{k} * n / 2U; }
[[nodiscard]] constexpr std::size_t scale_count(unsigned k, unsigned n) noexcept { return std::size_t{n} * (k / kGroup); }
[[nodiscard]] constexpr std::size_t matrix_bytes(unsigned k, unsigned n) noexcept {
    return code_bytes(k, n) + scale_count(k, n) * 2U;
}
// Rot form: nibbles (same tile layout) and one FP32 step per output and 128 inputs. Gate and up are ONE matrix of
// 2 x intermediate outputs in the paired column order (iu4a4_rot::paired_column).
[[nodiscard]] constexpr std::size_t rot_step_count(unsigned k, unsigned n) noexcept { return std::size_t{n} * (k / kBlock); }
[[nodiscard]] constexpr std::size_t rot_matrix_bytes(unsigned k, unsigned n) noexcept {
    return code_bytes(k, n) + rot_step_count(k, n) * 4U;
}
// The matrices of a layer's experts: gate and up, plus down in LayerMode::full. Both forms cost 4.25 bits per weight.
[[nodiscard]] constexpr std::uint64_t layer_bytes(unsigned hidden, unsigned intermediate, unsigned experts,
                                                  LayerMode mode = LayerMode::full,
                                                  Activation activation = Activation::h128) noexcept {
    if (mode == LayerMode::none) return 0U;
    if (activation == Activation::rot)
        return std::uint64_t{experts} * (rot_matrix_bytes(hidden, 2U * intermediate) +
                                         (mode == LayerMode::full ? rot_matrix_bytes(intermediate, hidden) : 0U));
    return std::uint64_t{experts} * (2U * matrix_bytes(hidden, intermediate) +
                                     (mode == LayerMode::full ? matrix_bytes(intermediate, hidden) : 0U));
}

}  // namespace strix::moe_core::grouped_iu4_g64
