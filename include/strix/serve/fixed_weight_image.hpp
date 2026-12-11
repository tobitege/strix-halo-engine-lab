#pragma once

#include "strix/env_flags.hpp"

namespace strix::serve {

// A decode-only weight image whose only eligible reduction is fixed at load (today the HIP SP4 head-only pack:
// BF16 attention and gates, SP4T head) can be bound as a fixed image: a constant request-weight label that does not
// retire tentative state, no per-pass timing resolver, the async advance admitted as for a stable image, and the
// ordinary BF16 prompt KV kept. Default on (the served FAST SP4 head instance: ids independent of the live width,
// C8 / C32 / C64 +4.6 / +3.6 / +4.2 % vs the per-request route); =0 keeps the per-request route of that pack.
inline constexpr auto kFixedWeightImageControl = "STRIX_SERVE_SP4_HEAD_FIXED_IMAGE";
inline constexpr auto kFixedWeightImageIdentity = "resident-fixed-weight-image@1";

[[nodiscard]] inline bool fixed_weight_image_requested() {
    static const bool requested = envcfg::flag(kFixedWeightImageControl, true, EnvFlagMatch::exact);
    return requested;
}

// The pack facts the loader reads. Only a decode-only calibrated pack with an SP4T head and BF16 attention/gate
// storage is a fixed image; every other pack keeps its route whatever the switch says.
struct FixedWeightImagePack {
    bool hip = false;
    bool calibrated = false;
    bool decode_only = false;
    bool sp4_head = false;
    bool bf16_attention = false;
    bool bf16_gate = false;

    [[nodiscard]] constexpr bool head_only() const noexcept {
        return hip && calibrated && decode_only && sp4_head && bf16_attention && bf16_gate;
    }
    [[nodiscard]] constexpr bool binds(bool requested) const noexcept { return requested && head_only(); }
};

}  // namespace strix::serve
