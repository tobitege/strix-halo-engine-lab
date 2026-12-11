#pragma once

#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_resident_route.hpp"
#include "strix/lowprec/integer_projection.hpp"
#include "strix/profiles/inkling2_mini.hpp"

namespace strix::inkling2 {

using MiniIntegerMode = lowprec::IntegerProjection;

inline constexpr std::array kMiniIntegerDenseRoles{
    MiniAttentionProjection::query, MiniAttentionProjection::key,
    MiniAttentionProjection::value, MiniAttentionProjection::output,
    MiniAttentionProjection::key_taps, MiniAttentionProjection::value_taps,
    MiniAttentionProjection::relative, MiniAttentionProjection::sink, MiniAttentionProjection::output_gate,
};

struct MiniIntegerSelection {
    MiniIntegerMode prefill_dense{}, prefill_moe{}, decode_dense{}, decode_moe{};

    [[nodiscard]] constexpr MiniIntegerMode dense(MiniAppendKind kind) const noexcept {
        return kind == MiniAppendKind::prefill ? prefill_dense : decode_dense;
    }
    [[nodiscard]] constexpr MiniIntegerMode moe(MiniAppendKind kind) const noexcept {
        return kind == MiniAppendKind::prefill ? prefill_moe : decode_moe;
    }
    [[nodiscard]] constexpr bool active() const noexcept {
        return prefill_dense != MiniIntegerMode::off || prefill_moe != MiniIntegerMode::off ||
               decode_dense != MiniIntegerMode::off || decode_moe != MiniIntegerMode::off;
    }
};

inline constexpr lowprec::Tier mini_integer_tier(profile::Name tier) {
    if (tier == profile::Name::fast) return lowprec::Tier::fast;
    if (tier == profile::Name::turbo) return lowprec::Tier::turbo;
    return lowprec::Tier::exact;
}

inline MiniIntegerSelection mini_integer_selection(const profile::Resolution& resolution) {
    const auto read = [&](std::string_view name) {
        const auto* entry = resolution.find(name);
        if (!entry || entry->value == "0") return MiniIntegerMode::off;
        if (mini_integer_tier(resolution.profile) == lowprec::Tier::exact)
            throw std::invalid_argument(std::string(entry->lever->env) + " requires --profile fast or turbo");
        if (entry->value == "w8a8") return MiniIntegerMode::w8a8;
        if (entry->value == "w4a8") return MiniIntegerMode::w4a8;
        if (entry->value == "w4a4") return MiniIntegerMode::w4a4;
        throw std::invalid_argument(std::string(entry->lever->env) + " must be 0, w8a8, w4a8 or w4a4");
    };
    return {read(kMiniIntegerPrefillDense), read(kMiniIntegerPrefillMoe),
            read(kMiniIntegerDecodeDense), read(kMiniIntegerDecodeMoe)};
}


inline constexpr MiniResidentRoute mini_integer_chunk_route(MiniAppendKind kind, unsigned rows, bool packed_decode,
                                                             bool w4a4_bound, bool cohort_rows, bool grouped_prefill,
                                                             bool integer_moe, bool fixed_prompt_rows = false) {
    auto route = mini_resident_chunk_route(kind, rows, packed_decode, w4a4_bound, cohort_rows, grouped_prefill,
                                           fixed_prompt_rows);
    if (integer_moe) route.packed_moe = false;
    return route;
}

}  // namespace strix::inkling2
