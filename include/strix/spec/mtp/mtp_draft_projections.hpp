#pragma once

#include "strix/env_flags.hpp"
#include "strix/levers.hpp"

#include <string_view>

namespace strix::spec {

// Storage the MTP drafter's projections run from: eh_projection, query/key/value/attention_output, the routed
// expert gate/up/down and the shared expert gate/up/down (11 matrices per MTP block).
//   loaded: the one-token draft chain reads the sidecar's stored format (Q8_0); the batched draft launchers (prompt
//           priming rows, the multi-session draft batch) implement only the copy branch and keep the Q4_0 copies.
//   q4_0:   every draft launcher reads a load-time round-to-nearest Q4_0 copy of each Q8_0 projection (per 32-block,
//           no calibration).
// The drafter only proposes: the target verifies every drafted row, so the choice changes acceptance and draft
// cost, never the emitted tokens (EXACT stays bitwise in every tier). The predictor's own KV cache is built with the
// same projections (teacher cache rows and the reused step-0 row), so the choice is also part of the predictor-cache
// identity: the runtime and the prefix-state cache identity take the one value resolved here.
//
// The default is drafter data (MtpDraftTarget::draft_projections, the target's measured choice); a drafter without
// a receipt keeps the incumbent q4_0 copies (a Qwen3.8 Flash-Next receipt, 46.8 -> 47.9 tok/s).
enum class MtpDraftProjections : unsigned char { loaded, q4_0 };

inline constexpr char mtp_draft_projections_env[] = "STRIX_MTP_DRAFT_Q4_ALL";

// The incumbent for a drafter whose target declares no measured storage.
inline constexpr MtpDraftProjections mtp_draft_projections_incumbent = MtpDraftProjections::q4_0;

// STRIX_MTP_DRAFT_Q4_ALL: unset or empty keeps `target_default`; "0..." selects the loaded storage, any other value
// the Q4_0 copies (the legacy byte-0 reader).
[[nodiscard]] constexpr MtpDraftProjections parse_mtp_draft_projections(const char* raw,
                                                                         MtpDraftProjections target_default) noexcept {
    if (!raw || !*raw) return target_default;
    return raw[0] == '0' ? MtpDraftProjections::loaded : MtpDraftProjections::q4_0;
}

[[nodiscard]] constexpr std::string_view mtp_draft_projections_name(MtpDraftProjections p) noexcept {
    return p == MtpDraftProjections::q4_0 ? "q4_0-rtn-copy" : "loaded";
}

// The resolved storage for a drafter whose target default is `target_default` (request scope first, then the process
// environment), recorded for the effective config.
[[nodiscard]] inline MtpDraftProjections resolve_mtp_draft_projections(MtpDraftProjections target_default) {
    const char* raw = levers::raw("STRIX_MTP_DRAFT_Q4_ALL");  // = mtp_draft_projections_env (literal for the census)
    const auto resolved = parse_mtp_draft_projections(raw, target_default);
    envcfg::record(mtp_draft_projections_env, raw, resolved == MtpDraftProjections::q4_0 ? "1" : "0");
    return resolved;
}

}  // namespace strix::spec
