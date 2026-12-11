#pragma once

#include "strix/engine_profile.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::profile::moe_prefill {

enum class Operand : std::uint8_t { incumbent, nvfp4, iu4, a8 };

inline constexpr std::string_view kLever = "moe_prefill_operand";
inline constexpr std::string_view kOff = "off";

[[nodiscard]] constexpr std::string_view word(Operand operand) {
    switch (operand) {
    case Operand::nvfp4: return "nvfp4";
    case Operand::iu4: return "iu4";
    case Operand::a8: return "a8";
    case Operand::incumbent: return kOff;
    }
    return {};
}

[[nodiscard]] constexpr Operand parse_operand(std::string_view value) {
    for (const auto operand : {Operand::nvfp4, Operand::iu4, Operand::a8})
        if (word(operand) == value) return operand;
    return Operand::incumbent;
}

[[nodiscard]] constexpr std::string_view identity(Operand operand) {
    switch (operand) {
    case Operand::nvfp4: return "grouped-nvfp4-w4a4-f32-v1";
    case Operand::iu4: return "grouped-iu4a4-rot-v1";
    case Operand::a8: return "grouped-kquant-a8g32-v1";
    case Operand::incumbent: return "v1";
    }
    return {};
}

struct Band {
    std::string_view id, device;
    Operand operand;
    std::uint64_t first, last;

    [[nodiscard]] constexpr bool covers(const Regime& regime) const noexcept {
        return regime.phase == Phase::prefill && regime.device == device &&
            ladder_band(regime.context, first, last, regime.lanes, 1U, 1U);
    }

    [[nodiscard]] constexpr bool matches(const LadderRow& row) const noexcept {
        return row.promotion == id && row.lever == kLever && row.value == word(operand) &&
            row.identity == identity(operand) && row.tier == Name::fast &&
            row.phase == Phase::prefill && row.device == device && row.band_bound &&
            row.min_context == first && row.max_context == last &&
            row.min_lanes == 1U && row.max_lanes == 1U;
    }
};

// Project the validated model-gen columns. Band coordinates are full request
// prompt lengths. Device chunk and resident image admission belong to the caller.
template<std::size_t N>
consteval auto bands(const std::string_view (&id)[N], const std::string_view (&device)[N],
                     const std::string_view (&operand)[N], const std::int64_t (&first)[N],
                     const std::int64_t (&last)[N]) {
    std::array<Band, N> result{};
    for (std::size_t index = 0; index < N; ++index) {
        result[index] = {id[index], device[index], parse_operand(operand[index]),
                         static_cast<std::uint64_t>(first[index]), static_cast<std::uint64_t>(last[index])};
    }
    return result;
}

// This cell is installed at the arithmetic selection point by the caller. Its
// reference key therefore contains the other effective engine settings as well.
inline constexpr Lever lever{
    .name = kLever, .env = "", .option = "", .value = {}, .builtin = kOff,
    .kind = Kind::bit_changing, .target = "grouped expert prefill operands", .off = kOff,
    .source = "gate v2 and interleaved timing per prompt band",
    .omit_builtin_fingerprint = true,
    .identity = {{{kOff, identity(Operand::incumbent)}, {word(Operand::nvfp4), identity(Operand::nvfp4)},
                  {word(Operand::iu4), identity(Operand::iu4)}, {word(Operand::a8), identity(Operand::a8)}}},
};

struct Selection {
    Operand operand = Operand::incumbent;
    std::string_view band{};
    bool probe = false;
    double speedup = 0.0;
};

// Empty request is automatic. "off" restores the incumbent. A band ID is a
// qualification probe and can execute only if the caller has bound its operand.
// The resolver ignores historical receipts and grants for these new cells.
[[nodiscard]] inline Selection resolve(Name tier, std::string_view request, const Regime& regime,
                                       const LadderArms& arms, std::span<const Band> candidates,
                                       std::span<const Operand> bound, std::span<const LadderRow> sealed) {
    if ((tier != Name::fast && tier != Name::turbo) || request == kOff || regime.phase != Phase::prefill) return {};
    Selection best{};
    for (const auto& band : candidates) {
        if ((!request.empty() && request != band.id) || !band.covers(regime) ||
            std::ranges::find(bound, band.operand) == bound.end())
            continue;
        const auto receipt = std::ranges::find_if(sealed, [&](const auto& row) { return band.matches(row); });
        LadderVerdict verdict{};
        if (receipt != sealed.end() && !arms.promotion_execution.empty()) {
            const auto value = word(band.operand);
            verdict = ladder_judge(std::span(&*receipt, 1U), kLever, value, Name::fast, regime, {}, identity(band.operand),
                                   arms.promotion_over(Name::fast, kLever, value));
        }
        if (verdict.rung == Rung::applies && verdict.row->speedup > best.speedup)
            best = {band.operand, band.id, false, verdict.row->speedup};
        else if (!request.empty() && verdict.rung == Rung::unmeasured)
            return {band.operand, band.id, true, 0.0};
    }
    return best;
}

} // namespace strix::profile::moe_prefill
