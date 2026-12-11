#pragma once

#include "strix/engine_profile.hpp"

namespace strix::weight {

inline constexpr std::string_view kSp4SplitKIdentity = "sp4.f16-group32-split-k128-fp32@1";

inline constexpr profile::Lever kSp4SplitKLever{
    .name = "sp4.split-k@1", .env = "STRIX_SP4_SPLIT_K", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "explicit FAST/TURBO candidate for HIP resident SP4 projections; awaits decode gate v2 and timing",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "sp4.f16-group32-scale-chain@1"}, {"1", kSp4SplitKIdentity}}},
    .omit_builtin_ladder = true,
};

inline bool sp4_split_k_enabled(const profile::Resolution& tier) {
    const auto* entry = tier.find(kSp4SplitKLever.name);
    if (!entry || entry->value == kSp4SplitKLever.builtin || entry->value == "off") return false;
    if (entry->value != kSp4SplitKLever.target)
        throw std::invalid_argument("STRIX_SP4_SPLIT_K requires 1 or 0");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_SP4_SPLIT_K requires FAST or TURBO");
    return true;
}

}  // namespace strix::weight
