#pragma once

// Serve presets (STRIX_SERVE_PRESET=<name>): one named set of switches bound as a unit, before anything reads them.
// One binder for the command line and the server (CLI = server): both call bind() with the same request shape, so a
// preset resolves to the same switches, the same tier and the same receipt in both. Nothing here names a model: a
// model adapter owns its preset table (data) and states the backend the whole set applies to.
//
// Rules:
//   - an explicit switch in the environment wins over the preset value (receipt source "explicit");
//   - the preset binds its tier when no tier was requested; an explicit different tier is refused, because the
//     members are admitted only under the preset tier;
//   - a backend other than the preset's is refused (no member is silently dropped);
//   - a preset marked tier_default is its tier's default execution on its backend: with STRIX_SERVE_PRESET unset, an
//     explicit request of that tier on that backend with the preset's drafter admitted binds it (receipt
//     "(tier-default)"); plain decode keeps the tier's own column (the plain set is a separate measured regime, bound
//     only by name), any other tier or backend is untouched, and STRIX_SERVE_PRESET=off opts out;
//     a named switch set follows the same rule through switch_set::Set::tier_default (its own switch =0 opts out);
//   - a preset may state a KV-cache precision word (Preset::kv); an explicit --kv wins (receipt source "explicit"),
//     and the launcher feeds the bound word into its own --kv request so the one KV resolver reads it;
//   - every resolved member is printed on ONE startup receipt line, plus the named switches this build does not
//     carry (pending=...), so a run states exactly what it ran.
#include "strix/engine_profile.hpp"

#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::profile::serve_preset {

inline constexpr char kEnv[] = "STRIX_SERVE_PRESET";
inline constexpr std::string_view kReceiptTag = "strix-serve-preset/v1";

struct Member {
    std::string_view lever;  // short receipt name
    std::string_view env;    // switch the member exports
    std::string_view value;  // preset value
};

struct Preset {
    std::string_view name;
    Name tier = Name::turbo;
    std::string_view backend;                      // the one backend every member applies to
    std::span<const Member> members;
    std::span<const std::string_view> pending{};   // switches the preset names that this build does not carry
    std::string_view kv{};                         // KV-cache precision word (--kv value); empty: not stated
    // Plain-decode members: when the preset's drafter does not run (drafter or speculation turned off), each one
    // replaces the member with the same switch (or adds its switch). A format that wins on speculative rounds can
    // lose on plain decode (acceptance moves with the weights), so the one binder picks the set from the request.
    std::span<const Member> plain{};
    // The tier's default execution on `backend` (see the rules above): measured wins of a tier are active by default.
    bool tier_default = false;
};

enum class Source { preset, explicit_env };

struct Bound {
    Member member;
    std::string value;
    Source source = Source::preset;
};

// The facts a launcher knows when it parses its own options.
struct Request {
    std::optional<Name> tier;        // explicit --profile, if any
    std::string_view backend;        // empty: host (CPU) execution
    bool drafter_off = false;        // explicit drafter option "off"
    bool speculation_off = false;    // explicit speculation off
    std::string_view kv{};           // explicit --kv word, if any (empty: none)
};

struct Binding {
    const Preset* preset = nullptr;
    Name tier = Name::standard;
    bool tier_explicit = false;
    bool drafter = false;            // the preset's block drafter stays admitted (not turned off explicitly)
    bool by_tier_default = false;    // bound as the tier's default (STRIX_SERVE_PRESET unset), not by name
    std::vector<Bound> levers;
    std::string kv;                  // bound KV word (empty: the preset states none)
    Source kv_source = Source::preset;

    [[nodiscard]] bool active() const noexcept { return preset != nullptr; }

    [[nodiscard]] std::string receipt() const {
        if (!preset) return {};
        std::string out(kReceiptTag);
        out += " preset=" + std::string(preset->name) + (by_tier_default ? "(tier-default)" : "") +
               " backend=" + std::string(preset->backend) +
               " tier=" + name(tier) + (tier_explicit ? "(explicit)" : "(preset)") +
               " drafter=" + (drafter ? "block(preset)" : "off(explicit)");
        for (const auto& bound : levers)
            out += " " + std::string(bound.member.env) + "=" + bound.value +
                   (bound.source == Source::preset ? "(preset)" : "(explicit)");
        if (!kv.empty()) out += " kv=" + kv + (kv_source == Source::preset ? "(preset)" : "(explicit)");
        if (!preset->pending.empty()) {
            out += " pending=";
            for (std::size_t i = 0; i < preset->pending.size(); ++i)
                out += (i ? "," : "") + std::string(preset->pending[i]);
        }
        return out;
    }
};

// The requested preset name, or empty when unset.
[[nodiscard]] inline std::string_view requested(const Lookup& env = {}) {
    const char* raw = environment(env, kEnv);
    return raw ? std::string_view(raw) : std::string_view{};
}

// Pure resolution (no environment change). Throws std::invalid_argument on an unknown preset, a backend the preset
// does not apply to, or an explicit tier other than the preset's.
[[nodiscard]] inline Binding resolve(std::span<const Preset> presets, const Request& request, const Lookup& env = {}) {
    Binding out;
    const auto wanted = requested(env);
    if (wanted == "off" || wanted == "0") return out;
    if (wanted.empty()) {
        // Unset: the tier's default preset, only under an explicit request of its tier, on its backend, with its
        // drafter admitted. Nothing else binds and nothing is refused here.
        if (!request.tier || request.drafter_off || request.speculation_off) return out;
        for (const auto& preset : presets)
            if (preset.tier_default && preset.tier == *request.tier && preset.backend == request.backend) {
                out.preset = &preset;
                out.by_tier_default = true;
                break;
            }
        if (!out.preset) return out;
    }
    for (const auto& preset : presets)
        if (!out.by_tier_default && preset.name == wanted) out.preset = &preset;
    if (!out.preset)
        throw std::invalid_argument(std::string(kEnv) + "=" + std::string(wanted) +
                                    " is not a preset of this model");
    const auto& preset = *out.preset;
    if (request.backend != preset.backend)
        throw std::invalid_argument(std::string(kEnv) + "=" + std::string(preset.name) + " applies only to backend " +
                                    std::string(preset.backend) + " (got " +
                                    (request.backend.empty() ? std::string("host") : std::string(request.backend)) +
                                    "): its members are not applicable here");
    if (request.tier && *request.tier != preset.tier)
        throw std::invalid_argument(std::string(kEnv) + "=" + std::string(preset.name) + " binds --profile " +
                                    name(preset.tier) + "; drop --profile " + name(*request.tier) +
                                    " or the preset");
    out.tier = preset.tier;
    out.tier_explicit = request.tier.has_value();
    out.drafter = !request.drafter_off && !request.speculation_off;
    out.levers.reserve(preset.members.size() + preset.plain.size());
    const auto bind_member = [&](const Member& member) {
        const char* raw = environment(env, member.env);
        if (raw != nullptr)
            out.levers.push_back({member, std::string(raw), Source::explicit_env});
        else
            out.levers.push_back({member, std::string(member.value), Source::preset});
    };
    const auto plain_of = [&](std::string_view key) -> const Member* {
        if (out.drafter) return nullptr;
        for (const auto& member : preset.plain)
            if (member.env == key) return &member;
        return nullptr;
    };
    for (const auto& member : preset.members) {
        const Member* plain = plain_of(member.env);
        bind_member(plain ? *plain : member);
    }
    if (!out.drafter)
        for (const auto& member : preset.plain) {
            bool listed = false;
            for (const auto& base : preset.members) listed = listed || base.env == member.env;
            if (!listed) bind_member(member);
        }
    if (!preset.kv.empty()) {
        out.kv = std::string(request.kv.empty() ? preset.kv : request.kv);
        out.kv_source = request.kv.empty() ? Source::preset : Source::explicit_env;
    }
    return out;
}

// Exports the preset-sourced members (explicit ones are already in the environment).
inline void apply(const Binding& binding, const Export& put = export_environment) {
    for (const auto& bound : binding.levers) {
        if (bound.source != Source::preset) continue;
        if (!put(std::string(bound.member.env).c_str(), bound.value.c_str()))
            throw std::runtime_error("cannot export preset switch " + std::string(bound.member.env));
    }
}

// The one binder both launchers call right after option parsing, before anything reads the members: resolves,
// exports, binds the tier when none was requested and prints the receipt line. Inactive (no preset): no effect.
inline Binding bind(std::span<const Preset> presets, const Request& request, std::optional<Name>& tier,
                    std::ostream* log, const Lookup& env = {}, const Export& put = export_environment) {
    auto binding = serve_preset::resolve(presets, request, env);
    if (!binding.active()) return binding;
    serve_preset::apply(binding, put);
    if (!tier) tier = binding.tier;
    if (log) *log << binding.receipt() << '\n';
    return binding;
}

}  // namespace strix::profile::serve_preset
