#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <string_view>

namespace strix::moe_core::expert_gemm {

enum class Override : std::uint8_t { table, w4a4, incumbent, fused };

inline constexpr std::string_view kFusedIdentity = "grouped-block-scaled-fused@1";
inline constexpr std::string_view kRegimeIdentity = "grouped-block-scaled-regime@1";
inline constexpr std::string_view kOverrideEnv = "STRIX_MOE_EXPERT_GEMM";

// Identity of a TURBO policy that can dispatch the fused body.
[[nodiscard]] constexpr std::string_view fused_policy_identity(Override over) noexcept {
    if (over == Override::table) return kRegimeIdentity;
    if (over == Override::fused) return kFusedIdentity;
    return {};
}

// Read once per process, after the entry point has bound its startup preset.
[[nodiscard]] inline Override override_from_env() {
    static const Override value = static_cast<Override>(
        ::strix::env_choice(kOverrideEnv.data(), 0U, {"table", "w4a4", "incumbent", "fused"}));
    return value;
}

// Form of the integer W4A4 body (Body::grouped_iu4a4), fixed at load because it selects the weight image:
//   rot    the rotated class of core/iu4a4_rot.hpp (grouped-iu4a4-rot): each 128-input block of the activation rows and of
//          the weight rows is rotated by the Hadamard transform; activations carry one integer relative scale per 32
//          inputs (one integer multiply-add per output and group, one convert + FMA per 128 inputs), weights one FP32
//          step per 128 inputs. This is what a policy of rotation 128 / group 32 selects ("g32" is the same word);
//   h128   the same rotation with FP32 scales per 64 inputs on both operands (the tiled core chain; "h32" is accepted
//          as the same word, the transform's wave-32 name);
//   plain  the 64-input form on the unrotated values and the unrotated image.
// STRIX_MOE_W4A4_ACT = policy (default: the model's [moe.a4_policy] rotation and group) | rot | g32 | h128 | h32 | plain.
enum class W4a4Activation : std::uint8_t { h128, plain, rot };
inline constexpr std::string_view kW4a4ActivationEnv = "STRIX_MOE_W4A4_ACT";
// given = false: no explicit variant (empty or "policy"), the model's policy decides.
[[nodiscard]] constexpr W4a4Activation parse_w4a4_activation(std::string_view value, bool& ok, bool& given) noexcept {
    given = value == "h128" || value == "h32" || value == "plain" || value == "rot" || value == "g32";
    ok = given || value.empty() || value == "policy";
    return value == "plain" ? W4a4Activation::plain : value == "rot" || value == "g32" ? W4a4Activation::rot : W4a4Activation::h128;
}
// Arm of the W4A4 quality plan (STRIX_MOE_W4A4_ARM): p1 (default) = gate / up and down at A4 on every layer the model's
// policy leaves at A4; p3 = p1 with the calibrated down smoothing folded into the up rows and the down columns at load
// (lowprec::a4::fold_down_smoothing; needs STRIX_MOE_W4A4_SMOOTH); p2 = gate / up at A4, the down on the incumbent
// kernel of the layer (its FP16 / A8 class) on every layer. A layer whose gate / up the policy keeps at A8 runs its
// incumbent kernels in every arm.
enum class W4a4Arm : std::uint8_t { p1, p2, p3 };
inline constexpr std::string_view kW4a4ArmEnv = "STRIX_MOE_W4A4_ARM";
[[nodiscard]] constexpr W4a4Arm parse_w4a4_arm(std::string_view value, bool& ok) noexcept {
    ok = value.empty() || value == "p1" || value == "p2" || value == "p3";
    return value == "p2" ? W4a4Arm::p2 : value == "p3" ? W4a4Arm::p3 : W4a4Arm::p1;
}
// STRIX_MOE_W4A4_SMOOTH = PREFIX: the calibration moments of the smoothing folds, one file PREFIX.L<layer>.moments per
// layer (strix-calib-moments-from-rows --layout diagonal over STRIX_IU4_TAP_DIR rows). Read at load by arm p3 and by a
// policy that asks for calibrated smoothing; a layer without a file keeps its unsmoothed image (named on the load line).
inline constexpr std::string_view kW4a4SmoothEnv = "STRIX_MOE_W4A4_SMOOTH";
// STRIX_MOE_W4A4_IMAGE = stream (default) | resident: how the rotated (g32) form holds the expert weights. stream keeps only
// the step table and the smoothing folds resident per layer and encodes the 4-bit codes of the layer from the stored experts
// into one shared scratch before each pass (the memory cost of the W4A4 images drops from ~0.53 byte per weight to the
// steps); resident builds the whole image at load. The two are bitwise equal.
inline constexpr std::string_view kW4a4ImageEnv = "STRIX_MOE_W4A4_IMAGE";
// stream = true for "stream" and empty; ok = false for any other value.
[[nodiscard]] constexpr bool parse_w4a4_image_stream(std::string_view value, bool& ok) noexcept {
    ok = value.empty() || value == "stream" || value == "resident";
    return value != "resident";
}

}  // namespace strix::moe_core::expert_gemm
