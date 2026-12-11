#pragma once
// Shared drafter levers: one table that every engine's block drafter (src/spec/dflash) resolves through, so the CLI
// and the server read the same value from the same place (serve_cli_parity_tests "drafter" case).
#include "strix/engine_profile.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::profile::drafter {

// Split-KV window block attention for the block drafter (src/attn_core/split_kv_window_decode.hpp): bit-changing,
// TURBO only, default off, HIP (gfx1151) drafter only. An explicit 1 outside TURBO or on another backend is refused
// at startup.
inline constexpr std::string_view kSplitKvWindow = "draft.split-kv-window";
inline constexpr std::string_view kSplitKvWindowEnv = "STRIX_DRAFT_SPLITKV_WINDOW";

// Split-half schedule of the split-KV window attention (launch_half / launch_half_lanes of the same file): 8-query
// half tiles over a clean ring, the block's K / V staged from the pass's rows. It writes the records of the split-KV
// window form (host oracle, bit for bit), so it is that lever's schedule and carries its tier: TURBO only, HIP only,
// default off, and an explicit 1 without STRIX_DRAFT_SPLITKV_WINDOW admitted is refused. Its identity names the
// half-tile program, which no device receipt has decided yet.
inline constexpr std::string_view kSplitHalf = "draft.split-half";
inline constexpr std::string_view kSplitHalfEnv = "STRIX_DFLASH_SPLIT_HALF";

// Shortlist LM head of the block drafter (strix/spec/dflash/shortlist_head.hpp): proposals come from the static,
// control and hot-rare candidates instead of the full vocabulary. Emitted ids are the verifier's and do not change
// under greedy verification, but the drafter's proposals, their confidences and the proposal digest do (the scalar
// reference scorer is not the arithmetic of the engine's full head), so acceptance can move: bit-changing, its own
// identity, opt-in under FAST / TURBO only, HIP only, default off until an acceptance receipt decides it. An explicit
// 1 elsewhere is refused.
inline constexpr std::string_view kShortlistHead = "draft.shortlist-head";
inline constexpr std::string_view kShortlistHeadEnv = "STRIX_DFLASH_SHORTLIST_HEAD";

// Ragged head rows of a cohort pass (row_ops::PackRaggedHeadRows): only the lanes' live proposal rows reach the head
// and the top-k. EXACT schedule on every tier and backend: every live pick and confidence equals the uniform pass bit
// for bit, so both values carry the incumbent identity. Default off until a timing receipt decides it.
inline constexpr std::string_view kRaggedHead = "draft.ragged-head";
inline constexpr std::string_view kRaggedHeadEnv = "STRIX_DFLASH_RAGGED_HEAD";

inline constexpr std::array<Lever, 4> kLevers{{
    {.name = kSplitKvWindow, .env = kSplitKvWindowEnv, .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "explicit TURBO measurement; correctness ticket wave dattn (device fixture vs the incumbent block "
               "attention), speed in the integrated preset",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "split-kv-window-wmma@1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = kSplitHalf, .env = "STRIX_DFLASH_SPLIT_HALF", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "explicit TURBO schedule of draft.split-kv-window; pending the device fixture (half-tile records == "
               "the stored 16-row records) and the generated-code reading of the 8-query program",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "split-kv-window-wmma@1+half-tiles@1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = kShortlistHead, .env = "STRIX_DFLASH_SHORTLIST_HEAD", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "explicit FAST / TURBO opt-in; pending an acceptance receipt against the full head and the binding of "
               "the candidates to the shared LM-head family",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "shortlist-head-fma8-reference@1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = kRaggedHead, .env = "STRIX_DFLASH_RAGGED_HEAD", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {}, .runnable = {true, true, true, true}, .target = "1", .off = "0",
     .source = "EXACT schedule (host oracle: ragged pass == uniform pass on every live row); pending a timing receipt",
     .omit_builtin_fingerprint = true, .same_bits = "0,1", .identity = {{{"0", "v1"}, {"1", "v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
}};
inline constexpr Engine kProfile{"block-drafter", "", kLevers, false, "block-drafter-turbo-v1"};

inline constexpr std::string_view kSplitKvWindowBackendRefusal =
    "STRIX_DRAFT_SPLITKV_WINDOW=1 requires the HIP (gfx1151) drafter";

// True when the drafter runs the split-KV window attention for this tier. Throws on an explicit 1 outside TURBO, and
// on an explicit 1 in TURBO when the drafter is not the HIP build (`hip_drafter` false): never silently off.
[[nodiscard]] inline bool split_kv_window(Name tier, bool hip_drafter, const Lookup& env = {}) {
    Inputs inputs;
    inputs.profile = tier;
    inputs.allow_pending = true;  // an explicit TURBO selection runs ahead of qualification (bit-changing, opt-in)
    inputs.env = [&env](const char* key) -> const char* {
        return std::string_view(key) == kSplitKvWindowEnv ? environment(env, key) : nullptr;
    };
    const char* raw = environment(inputs.env, kSplitKvWindowEnv);
    const bool asked = raw && envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
    if (asked && tier != Name::turbo)
        throw std::invalid_argument("STRIX_DRAFT_SPLITKV_WINDOW=1 requires the TURBO profile");
    if (tier != Name::turbo) return false;
    if (asked && !hip_drafter) throw std::invalid_argument(std::string(kSplitKvWindowBackendRefusal));
    const auto resolved = resolve(kProfile, inputs);
    const auto* entry = resolved.find(kSplitKvWindow);
    return entry && entry->value == "1";
}

namespace detail {
// An explicit 1 for `key` in the entry point's lookup (the flag parser of the lever rows).
[[nodiscard]] inline bool asked(const Lookup& env, std::string_view key) {
    const char* raw = environment(env, key);
    return raw && envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
}
// The row's value for the tier through the one resolver, reading only the row's own switch.
[[nodiscard]] inline bool resolved_on(Name tier, std::string_view lever, std::string_view key, const Lookup& env) {
    Inputs inputs;
    inputs.profile = tier;
    inputs.allow_pending = true;  // an explicit selection runs ahead of qualification (opt-in)
    inputs.env = [&env, key](const char* name) -> const char* {
        return std::string_view(name) == key ? environment(env, name) : nullptr;
    };
    const auto resolved = resolve(kProfile, inputs);
    const auto* entry = resolved.find(lever);
    return entry && entry->value == "1";
}
}  // namespace detail

inline constexpr std::string_view kSplitHalfBackendRefusal =
    "STRIX_DFLASH_SPLIT_HALF=1 requires the HIP (gfx1151) drafter";
inline constexpr std::string_view kShortlistHeadBackendRefusal =
    "STRIX_DFLASH_SHORTLIST_HEAD=1 requires the HIP (gfx1151) drafter";

// True when the drafter runs the split-half schedule. `window_admitted`: split_kv_window() resolved on for this
// drafter. Throws on an explicit 1 outside TURBO, on another backend, or without the split-KV window lever: never
// silently off.
[[nodiscard]] inline bool split_half(Name tier, bool hip_drafter, bool window_admitted, const Lookup& env = {}) {
    const bool wanted = detail::asked(env, kSplitHalfEnv);
    if (wanted && tier != Name::turbo)
        throw std::invalid_argument("STRIX_DFLASH_SPLIT_HALF=1 requires the TURBO profile");
    if (tier != Name::turbo) return false;
    if (wanted && !hip_drafter) throw std::invalid_argument(std::string(kSplitHalfBackendRefusal));
    if (wanted && !window_admitted)
        throw std::invalid_argument("STRIX_DFLASH_SPLIT_HALF=1 requires STRIX_DRAFT_SPLITKV_WINDOW=1");
    return detail::resolved_on(tier, kSplitHalf, kSplitHalfEnv, env);
}

// True when the drafter binds the shortlist head. Throws on an explicit 1 outside FAST / TURBO or on another backend.
[[nodiscard]] inline bool shortlist_head(Name tier, bool hip_drafter, const Lookup& env = {}) {
    const bool wanted = detail::asked(env, kShortlistHeadEnv);
    const bool tiered = tier == Name::fast || tier == Name::turbo;
    if (wanted && !tiered)
        throw std::invalid_argument("STRIX_DFLASH_SHORTLIST_HEAD=1 requires the FAST or TURBO profile");
    if (!tiered) return false;
    if (wanted && !hip_drafter) throw std::invalid_argument(std::string(kShortlistHeadBackendRefusal));
    return detail::resolved_on(tier, kShortlistHead, kShortlistHeadEnv, env);
}

// True when a cohort pass packs only its live head rows. EXACT on every tier and backend.
[[nodiscard]] inline bool ragged_head(Name tier, const Lookup& env = {}) {
    return detail::resolved_on(tier, kRaggedHead, kRaggedHeadEnv, env);
}

// Context projection rows per pass of the block drafter (src/spec/dflash/resident_plan.hpp): unset, empty or 0 keeps
// the incumbent 256-row pass; a whole number >= 256 widens the pass up to the target's dense rows, so a wide cohort's
// committed taps project in one pass. Drafter K/V only (verify keeps the target's ids). Opt-in under FAST / TURBO
// until a device receipt shows the wide pass bit-equal or qualifies it; an explicit value elsewhere, or a malformed or
// narrower value, is refused at startup.
inline constexpr std::string_view kContextRowsEnv = "STRIX_DRAFT_CONTEXT_ROWS";
inline constexpr unsigned kContextRowsMin = 256U;

[[nodiscard]] inline unsigned context_rows(Name tier, const Lookup& env = {}) {
    const char* raw = environment(env, kContextRowsEnv);
    if (raw == nullptr || *raw == '\0' || (raw[0] == '0' && raw[1] == '\0')) return 0U;
    unsigned long long rows = 0U;
    for (const char* c = raw; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9' || rows > 1000000ULL)
            throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS expects a whole row count >= 256");
        rows = rows * 10U + static_cast<unsigned long long>(*c - '0');
    }
    if (rows < kContextRowsMin || rows > 1000000ULL)
        throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS expects a whole row count >= 256");
    if (tier != Name::fast && tier != Name::turbo)
        throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS requires the FAST or TURBO profile");
    return static_cast<unsigned>(rows);
}

}  // namespace strix::profile::drafter
