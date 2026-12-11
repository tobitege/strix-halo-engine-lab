#pragma once
// Slot form of the 64-token block-tiled paged KV pool as one resolved value: the mode an engine binds
// (STRIX_PAGED_KV_MODE), the tier each mode needs, and the versioned identity it runs under.
//
//   mode              layout of a slot                                  identity                        tier
//   off               the incumbent contiguous KV (nothing bound)       (none)                          every tier
//   exact_bf16        every page exact_bf16                             kv-bf16-block64-v1              EXACT, FAST, TURBO
//   fast_f16v         every page fast_f16v                              kv-f16v-block64-v1              FAST, TURBO
//   fast_hybrid_int8  sink + recent pages exact_bf16, middle turbo_int8 kv-int8-hybrid-s<S>-r<R>-v1     FAST, TURBO
//   turbo_int8        every page turbo_int8                             kv-int8-block64-v1              TURBO
//
// exact_bf16 stores a permutation of the canonical BF16 rows and is the only bound mode EXACT admits. Every other
// bound mode changes bits: it is a candidate of its tier under its identity and stays off until its gate has run
// (strix/session/paged_kv_pool.hpp, paged_kv_hybrid_pool.hpp). Tiers are nested: a mode admitted at a tier is admitted
// at every faster tier. The sink and recent page counts of the hybrid mode are part of its identity, so two policies
// never share a cache or receipt key.
//
// Pure arithmetic: no environment read here (strix/paged_levers.hpp reads the switches and applies the profile).
#include "strix/session/paged_kv_hybrid_pool.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::session::paged_kv {

enum class Mode : std::uint32_t { off = 0, exact_bf16 = 1, fast_f16v = 2, fast_hybrid_int8 = 3, turbo_int8 = 4 };
inline constexpr Mode kModeDefault = Mode::off;
inline constexpr std::uint32_t kModeCount = 5U;

// Numerical tier of a run, slowest first. EXACT admits only bit-exact forms.
enum class Tier : std::uint32_t { exact = 0, fast = 1, turbo = 2 };

[[nodiscard]] constexpr std::string_view mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::off: return "off";
        case Mode::exact_bf16: return "exact_bf16";
        case Mode::fast_f16v: return "fast_f16v";
        case Mode::fast_hybrid_int8: return "fast_hybrid_int8";
        case Mode::turbo_int8: return "turbo_int8";
    }
    return "";
}
[[nodiscard]] constexpr std::string_view tier_name(Tier tier) noexcept {
    switch (tier) {
        case Tier::exact: return "exact";
        case Tier::fast: return "fast";
        case Tier::turbo: return "turbo";
    }
    return "";
}
// Unset and empty are the default (off); anything else must be one of the five names.
[[nodiscard]] constexpr Mode parse_mode(std::string_view value) {
    if (value.empty() || value == "off") return Mode::off;
    if (value == "exact_bf16") return Mode::exact_bf16;
    if (value == "fast_f16v") return Mode::fast_f16v;
    if (value == "fast_hybrid_int8") return Mode::fast_hybrid_int8;
    if (value == "turbo_int8") return Mode::turbo_int8;
    throw std::invalid_argument(
        "paged KV mode must be off, exact_bf16, fast_f16v, fast_hybrid_int8 or turbo_int8");
}

[[nodiscard]] constexpr bool bound(Mode mode) noexcept { return mode != Mode::off; }
[[nodiscard]] constexpr bool hybrid(Mode mode) noexcept { return mode == Mode::fast_hybrid_int8; }
// A mode that stores exactly the canonical BF16 bits (off binds nothing and keeps the incumbent bits).
[[nodiscard]] constexpr bool bit_exact(Mode mode) noexcept { return mode == Mode::off || mode == Mode::exact_bf16; }
// The slowest tier that admits `mode`.
[[nodiscard]] constexpr Tier required_tier(Mode mode) noexcept {
    switch (mode) {
        case Mode::off:
        case Mode::exact_bf16: return Tier::exact;
        case Mode::fast_f16v:
        case Mode::fast_hybrid_int8: return Tier::fast;
        case Mode::turbo_int8: return Tier::turbo;
    }
    return Tier::turbo;
}
[[nodiscard]] constexpr bool admitted(Mode mode, Tier tier) noexcept {
    return static_cast<std::uint32_t>(tier) >= static_cast<std::uint32_t>(required_tier(mode));
}
// Page layout of a uniform mode (every page of a slot has this kind). The hybrid mode has two (HybridLayout).
[[nodiscard]] constexpr LayoutKind uniform_kind(Mode mode) {
    switch (mode) {
        case Mode::exact_bf16: return LayoutKind::exact_bf16;
        case Mode::fast_f16v: return LayoutKind::fast_f16v;
        case Mode::turbo_int8: return LayoutKind::turbo_int8;
        case Mode::off:
        case Mode::fast_hybrid_int8: break;
    }
    throw std::invalid_argument("paged KV mode: not a uniform page layout");
}

// Bounds of the two hybrid counts: a page table of one slot holds at most 2^20 / 64 entries.
inline constexpr std::uint32_t kMaxPolicyPages = (1U << 20U) >> kPageShift;

// The resolved form of a run. `hybrid` is meaningful only under fast_hybrid_int8.
struct ModePolicy {
    Mode mode = kModeDefault;
    HybridPagePolicy hybrid{};

    friend constexpr bool operator==(const ModePolicy& a, const ModePolicy& b) noexcept {
        return a.mode == b.mode && (a.mode != Mode::fast_hybrid_int8 ||
            (a.hybrid.sink_pages == b.hybrid.sink_pages && a.hybrid.recent_pages == b.hybrid.recent_pages));
    }
};
[[nodiscard]] constexpr bool valid(const ModePolicy& policy) noexcept {
    return policy.mode != Mode::fast_hybrid_int8 ||
           (valid(policy.hybrid) && policy.hybrid.sink_pages <= kMaxPolicyPages &&
            policy.hybrid.recent_pages <= kMaxPolicyPages);
}
// Versioned identity of the bound form; empty for off (the incumbent KV keeps its own identity).
[[nodiscard]] inline std::string identity(const ModePolicy& policy) {
    switch (policy.mode) {
        case Mode::off: return {};
        case Mode::fast_hybrid_int8: return identity(policy.hybrid);
        case Mode::exact_bf16:
        case Mode::fast_f16v:
        case Mode::turbo_int8: return std::string(identity(uniform_kind(policy.mode)));
    }
    return {};
}

}  // namespace strix::session::paged_kv
