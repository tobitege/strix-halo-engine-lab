#pragma once

// Serve-level process switches that a named switch set (strix/profile/switch_set.hpp) may bind. A switch is listed here
// by the change that introduces it in the tree, so a set reports it as (bound) / (explicit) once it exists and as
// (absent) before. Engine lever tables list their own switches; this list holds the serve-core ones only.

#include "strix/env_flags.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <string_view>

namespace strix::serve {

// STRIX_SERVE_FIXED_DEPTH (strix/serve/fixed_kv_cohort.hpp FixedServeDepth: "1" every width, a row count >= 16 the
// program's own fixed-depth band, e.g. "512" = up to 64 live lanes at depth 7) and STRIX_SERVE_WIDE_MIXED_GRAPHS
// (strix/serve/mixed_verify.hpp) are read from the process environment by the serve core. The MoE decode member of the
// wide set is an engine lever (STRIX_INK_MOE_BLOCK_SCALED_DECODE), not a serve switch.
// STRIX_MOE_EXPERT_GEMM (moe_core/expert_gemm_select.hpp) is the shared MoE core's body override, read the same way.
// STRIX_SERVE_ROUND_CHAIN (strix/serve/round_chain.hpp): the chained served round of a managed fixed-depth cohort.
// STRIX_SERVE_DECODING_GROUP_ROWS (CohortConfig::decoding_group_rows, serve/cohort_decode.cpp) is the row budget of
// one prompt group beside decoding lanes.
// STRIX_SPEC_LAGGED_COMMIT (strix/serve/spec_lagged_commit.hpp): round N+1 is enqueued before round N's reply is read.
// STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND and STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL (serve/prepared_kv_write.hpp): the
// replayed verify window's K/V store in the fused prologue, and the prologue's programmatic launch edge.
// STRIX_SERVE_PREFILL_DRAIN (CohortConfig::prefill_drain_tokens, serve/cohort_decode.cpp) is the prompt-row budget
// that separate prompt passes may spend before the next decode round.
inline constexpr std::array<std::string_view, 9> kServeSwitches{
    "STRIX_SERVE_FIXED_DEPTH",
    "STRIX_SERVE_WIDE_MIXED_GRAPHS",
    "STRIX_MOE_EXPERT_GEMM",
    "STRIX_SERVE_ROUND_CHAIN",
    "STRIX_SERVE_DECODING_GROUP_ROWS",
    "STRIX_SPEC_LAGGED_COMMIT",
    "STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND",
    "STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL",
    "STRIX_SERVE_PREFILL_DRAIN",
};

[[nodiscard]] constexpr bool serve_switch_defined(std::string_view env) noexcept {
    for (const auto name : kServeSwitches)
        if (name == env) return true;
    return false;
}

// The serve switches are read by the serve core from the process environment (cached at first read), not from a
// profile lookup: a switch set that bound one into its lookup exports it here, once, before the first read. An
// explicit process value is never replaced; an exported value records as a default (envcfg::note_default_export).
// The one exporter of a serve preset's switches (STRIX_SERVE_PRESET: the wide switch set and the serve_preset table
// both write through it). An explicit process value is never replaced (returns true: the value is already there). A
// value the preset bound records as a default (envcfg::note_default_export); `user_value` (explicit in the caller's
// lookup, not in the process) records as the user's own value.
inline bool export_switch(const char* key, const char* value, bool user_value = false) {
    if (envcfg::lookup_unrecorded(key) != nullptr) return true;
#if defined(_WIN32)
    const bool ok = ::_putenv_s(key, value) == 0;
#else
    const bool ok = ::setenv(key, value, 0) == 0;
#endif
    if (ok && !user_value) envcfg::note_default_export(key, value);
    return ok;
}

// `lookup(name)` returns the bound value or nullptr; `explicit_value(name)` says the caller's lookup held the value
// before the set bound it (receipt and effective config call it set, not default). Returns the number exported.
template <class LookupFn, class ExplicitFn = bool (*)(const char*)>
inline std::size_t export_serve_switches(const LookupFn& lookup,
                                         const ExplicitFn& explicit_value = [](const char*) { return false; }) {
    std::size_t exported = 0;
    for (const auto name : kServeSwitches) {
        const std::string key(name);
        const char* value = lookup(key.c_str());
        if (value == nullptr || *value == '\0' || envcfg::lookup_unrecorded(key.c_str()) != nullptr) continue;
        if (export_switch(key.c_str(), value, explicit_value(key.c_str()))) ++exported;
    }
    return exported;
}

}  // namespace strix::serve
