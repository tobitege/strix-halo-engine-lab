#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/spec/mtp/mtp_draft_projections.hpp"

namespace strix {
// Qualified MTP draft sidecars and their decode profile (docs/engine/speculative/decode-defaults.md, D-055).
//
// The engine still takes every asset explicitly: a profile never chooses a file. It does two things:
//   - names a qualified draft, so `--mtp-draft-profile NAME` fills that draft's identity and provenance pins
//     (logical name, bytes, SHA-256, source repository/revision/path, converter revision and SHA-256s) and only
//     the local path (`--mtp-sidecar`) remains to be given; an explicit pin that disagrees is an error;
//   - gives the draft early-stop probability per backend (the default of `--mtp-spec-min-p` on HIP when the
//     sidecar's SHA-256 is a profiled draft; the CUDA serve resolves no draft identity yet, so its `--min-p`
//     default is the CUDA unprofiled value; an explicit value always wins). Each backend column holds only a value
//     qualified on that backend, and a caller selects a column only from a sidecar identity it verified:
//     HIP carries the measured values (D-022 base 0.85, D-055 distilled 0.7); CUDA keeps its legacy 0.7 for
//     every draft until an RTX receipt qualifies another value (no HIP number is promoted to CUDA).
// The probability only changes how many drafts a cycle proposes and which verify window runs; the target
// verifies every token, so tokens are those of the same command with the explicit value.
// The target model a draft was trained for (GGUF general.architecture, <arch>.block_count, <arch>.embedding_length).
// Drafter discovery binds a draft beside a model only when the model declares this identity.
struct MtpDraftTarget {
    std::string_view architecture;
    std::uint64_t layers, hidden;
    // The HIP engine verifies the drafted rows of this target in one batched window (known window,
    // src/spec/verify/compiled_speculative_verify.cpp compile_known_prefix_window). Without it every drafted row
    // costs a full serial forward, speculation cannot beat plain decode, and the shared resolver must not pick it
    // by default (the draft stays discoverable for an explicit --mtp run).
    bool batched_verify = false;
    // The window's grouped expert union: the A8 gate/up kernels, or, for a target whose EXACT MoE is the moe-wave-rows
    // per-row chain without A8 (Qwen4), the exact grouped profile (moe_exact_window_rows_profile; validate_resolved_mtp_cli).
    bool window_expert_union = true;
    // Without a shipped draft vocabulary the draft head may fall back to a context vocabulary (only ids already seen in
    // prompt+output, --mtp-draft-context-vocab) or keep the full head. A context head can never propose a first-seen
    // token, which caps acceptance on short prompts; a target without a profiled context head keeps the full Q8 head.
    bool context_draft_vocab = true;
    // Default draft depth when the target's verify window does not yet amortise wider windows (0: the bundle's depth
    // and window rows, the adaptive controller over 2/4/8-row windows). Qwen4 is 0 since its rows forms are shared:
    // same-build EXACT C1 (ids equal per prompt) adaptive vs depth 1: short -3.2 %, 2K -14.0 %, 32K TURBO -2.7 % time.
    // STRIX_MTP_PROFILE_DRAFT_DEPTH=1 restores the depth-1 cap.
    std::uint32_t default_draft_depth = 0;
    // Static draft vocabulary of a target without a shipped draft-vocab directory (0 = none: the full head or the
    // context head above). BPE ids are merge-rank ordered, so the ids below draft_prefix_rows are the frequent ones;
    // [draft_control_first, draft_control_end) are the tokenizer's added/control ids (rows from draft_control_end to
    // the head's padded row count are padding, not ids). The bundle passes them as the --mtp-draft-vocab spec
    // "prefix:P,controls:C-E" (mtp_draft_prefix_vocabulary_spec) together with the context head (prompt and output
    // ids outside the base set); the rows keep the target's Q8_0 head (no Q4 copy). Drafts are verified by the
    // target, so this changes acceptance and draft cost, never the emitted tokens.
    std::uint32_t draft_prefix_rows = 0, draft_control_first = 0, draft_control_end = 0;
    // Storage of the drafter's projections (spec::MtpDraftProjections): the incumbent Q4_0 copies unless the target
    // measured another; STRIX_MTP_DRAFT_Q4_ALL=0|1 overrides it. Proposals only (acceptance and draft cost).
    spec::MtpDraftProjections draft_projections = spec::mtp_draft_projections_incumbent;
};
// The --mtp-draft-vocab spec of a target's static prefix vocabulary (empty when the target has none).
[[nodiscard]] inline std::string mtp_draft_prefix_vocabulary_spec(const MtpDraftTarget& target) {
    if (!target.draft_prefix_rows) return {};
    auto spec = "prefix:" + std::to_string(target.draft_prefix_rows);
    if (target.draft_control_end > target.draft_control_first)
        spec += ",controls:" + std::to_string(target.draft_control_first) + "-" + std::to_string(target.draft_control_end);
    return spec;
}
inline constexpr MtpDraftTarget mtp_flash_next_target{"qwen4exp", 48U, 2560U, true};  // models/qwen3.8-flash-next.toml
// models/qwen4-35b-a3b.toml (same pack architecture, its own geometry: drafts never cross targets). Its drafted rows
// are verified in the same compiled window once the capability prompt route admits the contract's rows families
// (qwen_lever::prompt_capability); that route is on by default (STRIX_QWEN_PROMPT_CAPABILITY=0 = off, hip_decode_options).
// Draft vocabulary: the 98304 most frequent BPE ids plus the 33 added tokens 248044 (<|endoftext|>, also eos) ..
// 248076 (<|audio_pad|>) of the official tokenizer_config.json added_tokens_decoder; the head's rows
// 248077..248319 are padding to the 248320-row vocab. Base set: 98337 Q8_0 rows (of 248320).
// Projections: the loaded Q8_0 (gfx1151 Q4_K C1 CLI, qwen4-1207, adaptive depth, strict ABAB x3, ids equal: FAST code
// 1452.1 -> 1404.9 ms per 128 tokens, tokens per cycle 2.91 -> 3.12; prose 3636.0 -> 3608.0 ms per 256, 2.00 -> 2.12).
inline constexpr MtpDraftTarget mtp_qwen4_35b_a3b_target{"qwen4exp",
    static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::dims::layers),
    static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::dims::hidden), true, true, false, 0U,
    98304U, 248044U, 248077U, spec::MtpDraftProjections::loaded};
static_assert(mtp_qwen4_35b_a3b_target.draft_control_end <= model_data::qwen4_35b_a3b::dims::vocab &&
              mtp_qwen4_35b_a3b_target.draft_prefix_rows < mtp_qwen4_35b_a3b_target.draft_control_first,
              "the Qwen4 draft vocabulary ids lie inside the target vocabulary");

struct MtpDraftProfile {
    std::string_view name;
    std::string_view sidecar_sha256;
    std::string_view logical_name;
    std::uint64_t sidecar_bytes;
    std::string_view repository, revision, source_path;
    std::string_view converter_revision, converter_sha256, norm_converter_sha256;
    float hip_min_probability;   // qualified on HIP (Strix)
    float cuda_min_probability;  // qualified on CUDA (RTX serve); legacy 0.7 until an RTX receipt
    MtpDraftTarget target;
    // HIP min-p of the FAST tier where it was measured apart from the other tiers (< 0: hip_min_probability).
    // Applied on the single-request greedy route only (mtp_profile_tier_min_probability), the route it was measured on.
    float hip_min_probability_fast = -1.0F;
};

inline constexpr std::array<MtpDraftProfile, 4> mtp_draft_profiles{{
    // The published draft sidecar (D-022: min-p 0.85).
    {"base", "5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6",
     "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", 2786568256ULL,
     "unsloth/Qwen3.8-Flash-Next-GGUF", "38bb39ee97821de2c9009abb7e93950eec396e66",
     "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
     "6fcaa16f4b360649933a54d1f91ad40ed35c0e11",
     "6dab74eb519ea3b12787a28cc3fd5039ff65135ff14ba44321c9855edf1f8289",
     "c53604b9df72214ebfe492d05899042dd375a1e9d9aa03a5de87ab01f97d7730", 0.85F, 0.7F,
     mtp_flash_next_target},
    // Distilled drafts (branch mtp/distill, round 1 = D, round 2 = G): min-p 0.7.
    {"distill-d", "47cb2cbd35184726065eec9a21ea89d121988852eea037cb3464be4818966017",
     "mtp-Qwen3.8-Flash-Next-shared-distillD-Q8_0.gguf", 2786568256ULL,
     "local/mtp-distill", "f9eccbc789e860ca1b8402980830e410594eda52",
     "export/mtp-Qwen3.8-Flash-Next-shared-distillD-Q8_0.gguf",
     "f9eccbc789e860ca1b8402980830e410594eda52",
     "5dfead6ba7840f708945c1da3a288a3292e22e4dceb70630ccefab00cbba1366",
     "4ea7af3e68357e554eb75f47e40275d882f48406fcaced18af1eba71acbfac0c", 0.7F, 0.7F,
     mtp_flash_next_target},
    {"distill-g", "5516d3ce407783a424315b6a2a0d8b06341665bb3541b98e5db0fe944add4c3c",
     "mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf", 2786568256ULL,
     "local/mtp-distill", "1a0eed49be3995d8ea15eeb6dd370dd16d9c04db",
     "export/mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf",
     "1a0eed49be3995d8ea15eeb6dd370dd16d9c04db",
     "5dfead6ba7840f708945c1da3a288a3292e22e4dceb70630ccefab00cbba1366",
     "4ea7af3e68357e554eb75f47e40275d882f48406fcaced18af1eba71acbfac0c", 0.7F, 0.7F,
     mtp_flash_next_target},
    // Qwen4-35B-A3B, MTP weights updated upstream on 2026-12-07 (target weights unchanged): the published
    // unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (sha256 09ee7bbe..7cf6, 2006805984 bytes) re-laid
    // into the same 32-tensor census by tools/qwen4/mtp_relayout.py (byte copy; fused hc down_inject split by rows,
    // the head copies dropped for the shared target tensors; its norms already carry the +1 re-base).
    {"qwen4-1207", "ba542b5c2c3e7809faf292d334530c95cfff6e5ebf9cd3eecdea1302df874822",
     "qwen4-35b-a3b-mtp-1207-q8_0.gguf", 926117504ULL,
     "unsloth/Qwen4-35B-A3B-GGUF", "file-sha256:09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
     "MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf",
     "f988f8525f",
     "b673f6ffe87a4c029c9241f921044c02db3515ec07d684d4f2d978760ac71808",
     "b673f6ffe87a4c029c9241f921044c02db3515ec07d684d4f2d978760ac71808", 0.5F, 0.7F,
     mtp_qwen4_35b_a3b_target,
     // FAST min-p 0.35: gfx1151 Q4_K C1 CLI, Q8_0 projections, 3 interleaved rounds, ids equal: code 1404.9 -> 1394.1 ms,
     // prose 3627.2 -> 3566.8 ms (3/3 each); EXACT (3326/3232 -> 3619/3636) and TURBO (1422/1420 -> 1476/1483) keep 0.5.
     0.35F},
}};

// The recommended draft (final campaign: +10 % decode over the base draft at min-p 0.85).
inline constexpr std::string_view mtp_recommended_draft_profile = "distill-g";
// Directory beside the model where the published draft ships (the base draft's source path); every profiled draft
// is also found there by its logical name (drafter discovery).
inline constexpr std::string_view mtp_drafter_dir = "MTP";
static_assert(mtp_draft_profiles[0].source_path.starts_with("MTP/"), "the base draft ships in the drafter directory");

[[nodiscard]] constexpr bool mtp_draft_target_matches(const MtpDraftProfile& profile, std::string_view architecture,
                                                      std::uint64_t layers, std::uint64_t hidden) noexcept {
    return profile.target.architecture == architecture && profile.target.layers == layers &&
           profile.target.hidden == hidden;
}

inline constexpr const MtpDraftProfile* find_mtp_draft_profile(std::string_view name) noexcept {
    for (const auto& p : mtp_draft_profiles) if (p.name == name) return &p;
    return nullptr;
}
inline constexpr const auto& mtp_qwen4_draft_profile = mtp_draft_profiles.back();
static_assert(mtp_qwen4_draft_profile.name == "qwen4-1207");

inline constexpr const MtpDraftProfile* find_mtp_draft_profile_by_sha256(std::string_view sha256) noexcept {
    for (const auto& p : mtp_draft_profiles) if (p.sidecar_sha256 == sha256) return &p;
    return nullptr;
}

enum class MtpDraftBackend : unsigned char { hip, cuda };
// Default draft early-stop probability when the draft identity is not a profiled draft: HIP 0.5 (D-055),
// CUDA 0.7 (the serve default before per-draft profiles).
inline constexpr float mtp_unprofiled_draft_min_probability(MtpDraftBackend backend) noexcept {
    return backend == MtpDraftBackend::cuda ? 0.7F : 0.5F;
}
// The one resolver both backends use for an implicit draft min-p: the profile's column for that backend,
// else the backend's unprofiled default. Callers apply an explicit value before calling this.
inline constexpr float mtp_draft_backend_min_probability(const MtpDraftProfile* profile,
                                                         MtpDraftBackend backend) noexcept {
    if (profile == nullptr) return mtp_unprofiled_draft_min_probability(backend);
    return backend == MtpDraftBackend::cuda ? profile->cuda_min_probability : profile->hip_min_probability;
}

// Where a resolved draft min-p came from: an explicit value (0 included), the selected profile's backend
// column, or the backend's unprofiled default. A profile here is the identity the caller resolved (HIP: the
// sidecar SHA-256; the CUDA serve passes none until it keys a profile on the loaded sidecar's SHA-256).
struct MtpDraftMinProbability {
    float value;
    std::string_view source;  // "explicit" | "profile" | "unprofiled"
};
inline MtpDraftMinProbability resolve_mtp_draft_min_probability(std::optional<float> explicit_value,
                                                                const MtpDraftProfile* profile,
                                                                MtpDraftBackend backend) {
    if (explicit_value) {
        if (!(*explicit_value >= 0.0F && *explicit_value <= 1.0F))
            throw std::invalid_argument("draft min-p must be a finite value in [0, 1]");
        return {*explicit_value, "explicit"};
    }
    return {mtp_draft_backend_min_probability(profile, backend), profile ? "profile" : "unprofiled"};
}
} // namespace strix
