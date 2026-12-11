#pragma once
// Governed switches of the paged KV pool and the paged trigram lookup: one resolver for the CLI, the server and every
// backend. All four are opt-in: unset means the incumbent path, byte for byte.
//
//   STRIX_PAGED_KV_MODE         off (default) | exact_bf16 | fast_f16v | fast_hybrid_int8 | turbo_int8
//                               slot form of the 64-token block-tiled paged KV pool (strix/session/paged_kv_mode.hpp).
//                               exact_bf16 is EXACT; fast_f16v and fast_hybrid_int8 need FAST or TURBO; turbo_int8
//                               needs TURBO. A value below its tier is refused, never downgraded.
//   STRIX_PAGED_KV_SINK_PAGES   leading 64-token pages a hybrid slot keeps in BF16 (default 4, 0 .. 16384)
//   STRIX_PAGED_KV_RECENT_PAGES trailing 64-token pages a hybrid slot keeps in BF16 (default 4, 1 .. 16384)
//                               Both are parameters of fast_hybrid_int8 only and enter its identity
//                               (kv-int8-hybrid-s<S>-r<R>-v1); set with any other mode they are refused.
//   STRIX_PAGED_TRIGRAM_LOOKUP  0 (default) | 1: the paged-history trigram lookup drafter ahead of the neural drafter
//                               (strix/spec/lookup/paged_lookup_engine_adapter.hpp, paged-trigram-lookup-v1). Drafts
//                               only: the target verifies every token. FAST and TURBO admit it; EXACT declines it
//                               until an identity receipt covers its verify windows.
//
// Unknown values are rejected with the variable's name (no silent fallback). The resolved values are recorded for
// --print-effective-config through envcfg. Nothing here turns a form on: a profile column may name a value only after
// its gate and its device receipt.
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/session/paged_kv_mode.hpp"
#include "strix/spec/lookup/paged_lookup_engine_adapter.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::paged_levers {

namespace pkv = strix::session::paged_kv;

inline constexpr const char* kModeEnv = "STRIX_PAGED_KV_MODE";
inline constexpr const char* kSinkEnv = "STRIX_PAGED_KV_SINK_PAGES";
inline constexpr const char* kRecentEnv = "STRIX_PAGED_KV_RECENT_PAGES";
inline constexpr const char* kLookupEnv = "STRIX_PAGED_TRIGRAM_LOOKUP";

// Tier of a run for these levers. `quality` is a base tier plus depth and admits what EXACT admits.
[[nodiscard]] constexpr pkv::Tier tier_of(profile::Name name) noexcept {
    switch (name) {
        case profile::Name::fast: return pkv::Tier::fast;
        case profile::Name::turbo: return pkv::Tier::turbo;
        case profile::Name::standard:
        case profile::Name::quality: break;
    }
    return pkv::Tier::exact;
}

struct KvPolicy {
    pkv::ModePolicy form{};
    const char* origin = "default";  // "default" | "explicit"
};

// Pure resolution of the three KV values (nullptr or empty: unset). Throws std::invalid_argument naming the variable.
[[nodiscard]] inline KvPolicy kv_policy_from(const char* mode, const char* sink, const char* recent) {
    const auto set = [](const char* value) { return value != nullptr && value[0] != '\0'; };
    const auto pages = [](const char* name, const char* value, std::uint32_t lo) {
        std::uint64_t parsed = 0;
        std::size_t digits = 0;
        for (const char* c = value; *c != '\0'; ++c, ++digits) {
            if (*c < '0' || *c > '9' || digits >= 9U) detail::env_reject(name, value, "not a page count");
            parsed = parsed * 10U + static_cast<std::uint64_t>(*c - '0');
        }
        if (parsed < lo || parsed > pkv::kMaxPolicyPages)
            detail::env_reject(name, value, "out of range [" + std::to_string(lo) + ", " +
                std::to_string(pkv::kMaxPolicyPages) + "] pages");
        return static_cast<std::uint32_t>(parsed);
    };
    KvPolicy policy;
    if (set(mode)) {
        try {
            policy.form.mode = pkv::parse_mode(mode);
        } catch (const std::invalid_argument&) {
            detail::env_reject(kModeEnv, mode, "expected one of off, exact_bf16, fast_f16v, fast_hybrid_int8, turbo_int8");
        }
        policy.origin = "explicit";
    }
    const bool is_hybrid = pkv::hybrid(policy.form.mode);
    if (set(sink)) {
        if (!is_hybrid) detail::env_reject(kSinkEnv, sink, std::string("requires ") + kModeEnv + "=fast_hybrid_int8");
        policy.form.hybrid.sink_pages = pages(kSinkEnv, sink, 0U);
    }
    if (set(recent)) {
        if (!is_hybrid) detail::env_reject(kRecentEnv, recent, std::string("requires ") + kModeEnv + "=fast_hybrid_int8");
        policy.form.hybrid.recent_pages = pages(kRecentEnv, recent, 1U);
    }
    return policy;
}

// Process-wide resolution (read once, recorded).
[[nodiscard]] inline const KvPolicy& kv_policy() {
    static const KvPolicy policy = [] {
        const char* mode = envcfg::lookup_unrecorded(kModeEnv);
        // The pure resolver decides and names the refusal; the typed reads below validate the same values again and
        // record them (choice index == pkv::Mode).
        const KvPolicy resolved = kv_policy_from(mode, envcfg::lookup_unrecorded(kSinkEnv),
            envcfg::lookup_unrecorded(kRecentEnv));
        static_cast<void>(env_choice("STRIX_PAGED_KV_MODE", 0U,
            {"off", "exact_bf16", "fast_f16v", "fast_hybrid_int8", "turbo_int8"}));
        static_cast<void>(envcfg::number<std::uint32_t>("STRIX_PAGED_KV_SINK_PAGES", 4U, 0U, pkv::kMaxPolicyPages));
        static_cast<void>(envcfg::number<std::uint32_t>("STRIX_PAGED_KV_RECENT_PAGES", 4U, 1U, pkv::kMaxPolicyPages));
        envcfg::record(kModeEnv, mode, std::string(pkv::mode_name(resolved.form.mode)));
        return resolved;
    }();
    return policy;
}

// Empty when `tier` admits the form, else the observable reason. Baseline runs keep the incumbent KV.
[[nodiscard]] inline std::string kv_tier_refusal(const pkv::ModePolicy& form, profile::Name tier, bool baseline) {
    if (!pkv::bound(form.mode)) return {};
    const std::string value = std::string(kModeEnv) + "=" + std::string(pkv::mode_name(form.mode));
    if (baseline) return value + " refused: a baseline run keeps the incumbent KV";
    if (pkv::admitted(form.mode, tier_of(tier))) return {};
    return value + " (" + pkv::identity(form) + ") requires a " +
           (pkv::required_tier(form.mode) == pkv::Tier::turbo ? "TURBO" : "FAST or TURBO") + " profile";
}
inline void require_kv_tier(const pkv::ModePolicy& form, profile::Name tier, bool baseline) {
    if (const auto refusal = kv_tier_refusal(form, tier, baseline); !refusal.empty())
        throw std::invalid_argument(refusal);
}
// A route that has no paged form yet (a launcher that reads the contiguous KV) refuses a bound mode by name.
[[nodiscard]] inline std::string kv_route_refusal(const pkv::ModePolicy& form, bool route_paged, const char* route) {
    if (!pkv::bound(form.mode) || route_paged) return {};
    return std::string(kModeEnv) + "=" + std::string(pkv::mode_name(form.mode)) + " refused: route " + route +
           " reads the contiguous KV only (no paged form yet)";
}

// ---- paged trigram lookup ---------------------------------------------------------------------------------------------
[[nodiscard]] inline lookup::PagedLookupMode lookup_mode_from(const char* value) {
    if (value == nullptr || value[0] == '\0') return lookup::paged_lookup_default;
    const std::string text(value);
    if (text == "0") return lookup::PagedLookupMode::off;
    if (text == "1") return lookup::PagedLookupMode::on;
    detail::env_reject(kLookupEnv, value, "expected 0 or 1");
}
[[nodiscard]] inline lookup::PagedLookupMode lookup_mode() {
    static const lookup::PagedLookupMode mode = [] {
        // The flag read records the switch; the strict parse rejects anything but 0 and 1.
        const bool on = envcfg::flag("STRIX_PAGED_TRIGRAM_LOOKUP", false, EnvFlagMatch::exact);
        const auto resolved = lookup_mode_from(envcfg::lookup_unrecorded(kLookupEnv));
        static_cast<void>(on);
        return resolved;
    }();
    return mode;
}
// FAST and TURBO admit the lookup drafter; EXACT, quality and baseline runs decline it (Admission::tier).
[[nodiscard]] constexpr bool lookup_tier_admitted(profile::Name tier, bool baseline) noexcept {
    return !baseline && (tier == profile::Name::fast || tier == profile::Name::turbo);
}

// One line for --print-effective-config and receipts: the resolved forms and their identities.
[[nodiscard]] inline std::string describe(const pkv::ModePolicy& form, lookup::paged_engine::Admission lookup_admission) {
    std::string out = "paged_kv mode=" + std::string(pkv::mode_name(form.mode));
    if (pkv::bound(form.mode)) out += " identity=" + pkv::identity(form);
    if (pkv::hybrid(form.mode))
        out += " sink_pages=" + std::to_string(form.hybrid.sink_pages) + " recent_pages=" +
               std::to_string(form.hybrid.recent_pages);
    out += std::string(" paged_lookup=") + lookup::paged_engine::admission_name(lookup_admission);
    if (lookup_admission == lookup::paged_engine::Admission::on)
        out += " identity=" + std::string(lookup::device_paged_lookup_identity);
    return out;
}

}  // namespace strix::paged_levers
