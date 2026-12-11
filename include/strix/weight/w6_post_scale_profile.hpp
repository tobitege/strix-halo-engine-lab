#pragma once

#include "strix/engine_profile.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::weight {

// CUDA W6 (q6p32) scale-after-accumulate (cuda/core/lowprec/row_weight.cuh, W6ScalePolicy). Off is the EXACT
// bf16(scale * code) weight contract; decode / wide / all select the post-scale producer per regime (TilesM = 1 plus
// local split; TilesM = 2 reuse; both). The profile exports STRIX_CUDA_W6_POST_SCALE, which the resident projection reads.
inline constexpr profile::Lever kCudaW6PostScaleLever{
    .name = "cuda.w6-post-scale", .env = "STRIX_CUDA_W6_POST_SCALE", .option = "",
    .value = {"", "all", "", "all"},
    .builtin = "off", .kind = profile::Kind::bit_changing,
    .ready = {false, true, false, true}, .runnable = {},
    .target = "all", .off = "off",
    .source = "awaits gate v2 and tk_runner58 per-kernel / C1-C8 timing receipts for CUDA W6 rows",
    .omit_builtin_fingerprint = true,
    .identity = {{{"off", "cuda.w6.pre-scale-bf16@1"}, {"decode", "cuda.w6.post-scale-k32@2"},
                  {"wide", "cuda.w6.post-scale-k32@2"}, {"all", "cuda.w6.post-scale-k32@2"}}},
    // Additive opt-in: off is the execution before the row existed, so existing ladder receipt keys stay valid.
    .omit_builtin_ladder = true,
};

// Resolved W6 scale policy. decode: TilesM = 1 producer and local split (M <= 16 tiles); wide: TilesM = 2 reuse
// producer (C64-class M); all: both. decode and wide are declared values of the row (identities above); without their own
// ladder receipt an explicit one resolves unqualified (benchmark arm), like every unmeasured explicit value.
enum class W6PostScale : unsigned char { off, decode, wide, all };

// The one resolver of the row for every product path (profile::apply_tensor_w6, CLI and server): a non-off value is
// refused outside FAST and TURBO, an unknown value always.
[[nodiscard]] inline W6PostScale cuda_w6_post_scale(const profile::Resolution& tier) {
    const auto& lever = kCudaW6PostScaleLever;
    const auto* entry = tier.find(lever.name);
    if (!entry || entry->value.empty() || entry->value == lever.builtin || entry->value == lever.off)
        return W6PostScale::off;
    const auto value = entry->value == "decode" ? W6PostScale::decode : entry->value == "wide" ? W6PostScale::wide :
        entry->value == "all" ? W6PostScale::all : W6PostScale::off;
    if (value == W6PostScale::off)
        throw std::invalid_argument(std::string(lever.env) + " must be off, decode, wide or all");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument(std::string(lever.env) + " requires FAST or TURBO");
    return value;
}

}  // namespace strix::weight
