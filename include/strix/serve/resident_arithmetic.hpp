#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/serve/fixed_spec_round.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

// Bound at server construction. The width and membership of a pass are
// scheduling inputs and cannot select a different FAST numerical identity.
struct ResidentArithmeticPolicy {
    static constexpr auto width_trials_control = "STRIX_FAST_WIDTH_TRIALS";
    // CUDA FAST grouped BF16 MoE, bound once at load. On: the FAST default and an explicit 1 bind the
    // width-independent image (lowprec::kCudaFixedGroupedBf16DecodeIdentity: the same BF16 tile from one row for
    // decode and verify), so no live width selects a different MoE program. "1" forces it, any other set text keeps
    // packed R1, unset selects by the served regime (cuda_fixed_grouped_wins): the grouped and packed images are
    // different FAST identities, so the choice is made at startup from the configuration, never from the live width.
    static constexpr auto cuda_fixed_grouped_control = "STRIX_CUDA_FAST_GROUPED_MOE";

    enum class CudaFixedGroupedMode { regime, on, off };

    // The startup facts the CUDA grouped default reads: admitted speculation (verify rounds of 1 + drafts rows per
    // lane) and the configured lanes (strix-serve --slots / its default; the command line is one lane).
    struct ServedMoeRegime {
        bool speculation = false;
        unsigned lanes = 1U;
    };

    // Measured crossovers by configured lanes (one data table; the regime never reads the live width). A crossover
    // binds grouped at exactly one configured lane when `single_lane`, and from `min_lanes` configured lanes up.
    struct CudaGroupedCrossover {
        bool single_lane = false;
        unsigned min_lanes = 0U;
    };
    // Speculation on (RTX PRO, FAST zero flags): grouped vs packed C1 +5.2 % (tk_runner45), C8 -10.6 % AB+BA
    // (tk_runner48 t48-zk1/zk2), C32 +43 %, C64 +60 % (tk_runner45); C2/C4/C16 unmeasured stay packed (main's image).
    static constexpr CudaGroupedCrossover kCudaFixedGroupedSpeculation{.single_lane = true, .min_lanes = 32U};
    // Speculation off: C1/C2/C4 -24/-12/-18 % (single run), C64 x128 +81 %; C8/C16/C32 unmeasured -> from 32 lanes.
    static constexpr CudaGroupedCrossover kCudaFixedGroupedPlain{.single_lane = false, .min_lanes = 32U};

    bool fixed_fast = false;
    bool hip = false;
    bool width_trials = false;
    bool cuda_fixed_grouped = false;
    // TURBO nests FAST (profile::includes_fast): on CUDA it binds the FAST fixed image and the FAST fixed mixed-pass
    // kind (cuda_fixed_family). `fixed_fast` stays FAST only: TURBO still admits explicit width-dependent trials.
    bool turbo = false;

    [[nodiscard]] static constexpr ResidentArithmeticPolicy served(profile::Name tier, bool hip,
                                                                    bool width_trials = false,
                                                                    bool cuda_fixed_grouped = false) noexcept {
        const bool fast = tier == profile::Name::fast;
        return {fast, hip, width_trials, profile::includes_fast(tier) && !hip && cuda_fixed_grouped,
                tier == profile::Name::turbo};
    }

    [[nodiscard]] static constexpr CudaFixedGroupedMode cuda_fixed_grouped_mode(const char* text) noexcept {
        if (text == nullptr || *text == '\0') return CudaFixedGroupedMode::regime;
        return std::string_view{text} == "1" ? CudaFixedGroupedMode::on : CudaFixedGroupedMode::off;
    }

    // Unset, STRIX_SERVE_FIXED_ROUND (CUDA FAST/TURBO, bound at serve load) makes the fixed image the default;
    // otherwise the served regime decides. An explicit 1 / other value keeps its meaning.
    [[nodiscard]] static CudaFixedGroupedMode cuda_fixed_grouped_mode() {
        const auto mode = cuda_fixed_grouped_mode(envcfg::text(cuda_fixed_grouped_control));
        return mode == CudaFixedGroupedMode::regime && FixedSpecRound::active() ? CudaFixedGroupedMode::on : mode;
    }

    [[nodiscard]] static constexpr CudaGroupedCrossover cuda_fixed_grouped_crossover(bool speculation) noexcept {
        return speculation ? kCudaFixedGroupedSpeculation : kCudaFixedGroupedPlain;
    }

    // Which measured side of the crossover the configured lanes fall on (the receipt's reason).
    [[nodiscard]] static constexpr std::string_view cuda_fixed_grouped_reason(ServedMoeRegime regime) noexcept {
        const CudaGroupedCrossover rule = cuda_fixed_grouped_crossover(regime.speculation);
        if (regime.lanes >= rule.min_lanes) return regime.speculation ? "spec-wide" : "plain-wide";
        if (rule.single_lane && regime.lanes <= 1U) return "spec-one-lane";
        return regime.speculation ? "spec-narrow" : "plain-narrow";
    }

    [[nodiscard]] static constexpr bool cuda_fixed_grouped_wins(ServedMoeRegime regime) noexcept {
        const CudaGroupedCrossover rule = cuda_fixed_grouped_crossover(regime.speculation);
        return regime.lanes >= rule.min_lanes || (rule.single_lane && regime.lanes <= 1U);
    }

    [[nodiscard]] static constexpr bool cuda_fixed_grouped_requested(CudaFixedGroupedMode mode,
                                                                     ServedMoeRegime regime) noexcept {
        return mode == CudaFixedGroupedMode::on ||
               (mode == CudaFixedGroupedMode::regime && cuda_fixed_grouped_wins(regime));
    }

    // The MoE fact STRIX_SERVE_FIXED_ROUND binds with (FixedSpecRound::bind, before the round is active): the switch's
    // own text wins; unset, the round binds the grouped image at any configured lanes. The speculation crossover above
    // (packed at 2-16 lanes) was measured with the priced round, whose verify is the narrow per-lane image; the wide
    // round verifies lanes x 8 rows in one grouped pass, which is its purpose (rf_widespec6: the table kept the round
    // off at --slots 8, so C8 never armed it; the round armed at C8 under --slots 64 ran 408.8 vs 260.3 tok/s).
    [[nodiscard]] static bool fixed_round_grouped_regime(unsigned configured_lanes) {
        (void)configured_lanes;
        return cuda_fixed_grouped_mode(envcfg::text(cuda_fixed_grouped_control)) != CudaFixedGroupedMode::off;
    }

    // The decode-step qualification plan reads only the explicit switch (its plan binds `all` or `0` itself).
    [[nodiscard]] static bool cuda_fixed_grouped_forced() {
        return cuda_fixed_grouped_mode() == CudaFixedGroupedMode::on;
    }

    // One startup receipt for CUDA FAST: the switch mode, the regime facts, the rule and the bound image.
    static bool report_cuda_fixed_grouped(CudaFixedGroupedMode mode, ServedMoeRegime regime, std::ostream& out) {
        const bool on = cuda_fixed_grouped_requested(mode, regime);
        out << "strix-cuda-grouped-moe/v1 mode="
            << (mode == CudaFixedGroupedMode::on ? "forced-on" : mode == CudaFixedGroupedMode::off ? "forced-off" : "regime")
            << " speculation=" << (regime.speculation ? "on" : "off") << " lanes=" << regime.lanes
            << " rule=speculation:" << (kCudaFixedGroupedSpeculation.single_lane ? "1|" : "") << ">="
            << kCudaFixedGroupedSpeculation.min_lanes << ",plain:" << (kCudaFixedGroupedPlain.single_lane ? "1|" : "")
            << ">=" << kCudaFixedGroupedPlain.min_lanes << " reason="
            << (mode == CudaFixedGroupedMode::regime ? cuda_fixed_grouped_reason(regime) : std::string_view{"switch"})
            << " choice="
            << (on ? lowprec::kCudaFixedGroupedBf16DecodeIdentity : std::string_view{"packed-r1"}) << '\n';
        return on;
    }

    // Width trials from the process; the CUDA fixed grouped image is not a process read (it is bound once with the
    // regime, mini_bind_cuda_fixed_grouped): readers of the bound fact use bound().
    [[nodiscard]] static ResidentArithmeticPolicy from_env(profile::Name tier, bool hip) {
        return bound(tier, hip, false);
    }

    [[nodiscard]] static ResidentArithmeticPolicy bound(profile::Name tier, bool hip, bool cuda_fixed_bound) {
        const bool fast = tier == profile::Name::fast;
        return served(tier, hip, fast && envcfg::flag(width_trials_control, false, EnvFlagMatch::exact),
                      cuda_fixed_bound);
    }

    [[nodiscard]] constexpr bool cuda_fast() const noexcept { return fixed_fast && !hip; }
    // CUDA FAST or TURBO (TURBO nests FAST): the tiers that bind the fixed grouped image and the fixed mixed-pass kind.
    [[nodiscard]] constexpr bool cuda_fixed_family() const noexcept { return (fixed_fast || turbo) && !hip; }

    // The one CUDA grouped-image rule of strix-serve and the command line. `requested`: the
    // STRIX_INK_WIDE_GROUPED_MOE text, empty for the FAST profile default. `all` is always the fixed image; with the
    // switch on, FAST and TURBO (TURBO nests FAST) bind it for the profile default, and FAST also for 1
    // (STRIX_FAST_WIDTH_TRIALS=1 keeps an explicit 1 on its 33-row qualification form). An explicit 1 in TURBO and the
    // switch off keep their incumbent forms.
    [[nodiscard]] constexpr bool binds_cuda_fixed_grouped(std::string_view requested) const noexcept {
        if (requested == lowprec::kCudaFixedGroupedBf16Value) return true;
        if (!cuda_fixed_family() || !cuda_fixed_grouped) return false;
        return requested.empty() || (requested == "1" && cuda_fast() && !width_trials);
    }

    // The explicit text of a resolved STRIX_INK_WIDE_GROUPED_MOE entry (environment, --set, or the resident step
    // plan's overlay; "0" for an explicit off), empty for the profile column.
    [[nodiscard]] static std::string_view explicit_grouped_text(const profile::Entry& entry) noexcept {
        if (entry.status == profile::Status::off) return "0";
        if (entry.status == profile::Status::explicit_env || entry.status == profile::Status::explicit_cli)
            return entry.value;
        return {};
    }

    // STRIX_CUDA_FAST_GROUPED_MOE (1, or unset in a winning regime) binds the fixed image into the resolution itself, once, before anything reads it:
    // the entry then holds `all`, so the profile receipt, the configuration receipt, every later binding (strix-serve,
    // the command line, the decode-step gate) and the profile fingerprint name one MoE identity. An explicit 0 (the
    // environment, or the step plan's STEP_MOE=0 control), an explicit 1 in TURBO or under STRIX_FAST_WIDTH_TRIALS=1
    // and the switch off keep their entry; the TURBO profile default binds as FAST's does (TURBO nests FAST). `route_ok`: no MoE route override (route prune, the grouped decode flag,
    // integer MoE decode); with one the switch declines (receipt) and that route keeps its own MoE.
    bool bind_fixed_grouped_entry(profile::Entry* entry, bool route_ok, std::ostream& out) const {
        if (entry == nullptr || !cuda_fixed_family() || !cuda_fixed_grouped) return false;
        const auto text = explicit_grouped_text(*entry);
        if (text == lowprec::kCudaFixedGroupedBf16Value) return true;
        if (!binds_cuda_fixed_grouped(text)) return false;
        const std::string setting = entry->lever ? std::string(entry->lever->name) : std::string(kHipWideGroupedSwitch);
        const std::string requested = text.empty() ? std::string("fast-default") : std::string(text);
        if (!route_ok) {
            profile::record_decline({setting, requested, entry->value, profile::DeclineOrigin::conflict,
                turbo ? "CUDA TURBO" : "CUDA FAST",
                "STRIX_CUDA_FAST_GROUPED_MOE: the route has a MoE override (route prune, grouped or integer decode)"},
                out);
            return false;
        }
        profile::record_decline({setting, requested, std::string(lowprec::kCudaFixedGroupedBf16DecodeIdentity),
            profile::DeclineOrigin::backend, turbo ? "CUDA TURBO" : "CUDA FAST",
            "STRIX_CUDA_FAST_GROUPED_MOE binds one width-independent grouped image"}, out);
        entry->value = std::string(lowprec::kCudaFixedGroupedBf16Value);
        entry->requested = entry->value;  // bound, not declined (entry_declined)
        if (text.empty()) entry->status = profile::Status::set;
        entry->reason = "STRIX_CUDA_FAST_GROUPED_MOE (" + requested + "): one width-independent grouped image";
        return true;
    }

    // strix-serve and the command line on CUDA: the grouped capability STRIX_INK_WIDE_GROUPED_MOE binds (min_rows 0:
    // packed R1). `wide`: the resolution engaged the lever (explicit 1/all, or `all` from bind_fixed_grouped_entry);
    // `explicit_fixed`: the resolution holds `all` (environment, the resident step plan overlay or the switch);
    // `explicit_text`: the raw process setting (nullptr: the FAST default, which goes through the shared resolver,
    // declines on CUDA and prints its strix-hip-moe-default line); `route_ok`: no MoE route override. Only the
    // resolved entry selects the fixed image: a raw process text never does (so STEP_MOE=0 stays packed).
    [[nodiscard]] lowprec::ExpertBatchDecodeCapability bind_cuda_grouped_switch(bool wide, bool explicit_fixed,
        const char* explicit_text, bool route_ok, lowprec::DeviceCaps caps, std::string_view setting,
        std::ostream& out) const {
        (void)setting;
        if (!wide) return {};
        const std::string_view text = explicit_fixed ? lowprec::kCudaFixedGroupedBf16Value
            : explicit_text ? std::string_view{explicit_text} : std::string_view{};
        const auto grouped = lowprec::expert_batch_decode_capability(caps, explicit_fixed);
        if (text.empty()) {
            const auto decision = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda",
                .grouped_device = grouped.min_rows != 0U, .packed_route = route_ok, .cuda_fixed = false});
            report_hip_moe_default(decision, kHipWideGroupedSwitch, "fast-default", profile::DeclineOrigin::backend, out);
            if (!decision.grouped) return {};
        }
        if (grouped.min_rows == 0U) throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires a CUDA SM120 device");
        return grouped;
    }

    [[nodiscard]] constexpr ResidentAppendKind mixed_kind(ResidentAppendKind width_kind) const noexcept {
        return cuda_fixed_family() && width_kind == ResidentAppendKind::decode ? ResidentAppendKind::verify : width_kind;
    }

    // The mixed pass picks its append kind by row count unless FAST (or TURBO, which nests it) fixes it (CUDA: decode
    // kind above the verify width); the HIP mixed pass always appends with the verify kind. A width-dependent kind
    // makes a prompt that shares a pass with live lanes width-dependent.
    [[nodiscard]] constexpr bool width_dependent_mixed_kind() const noexcept { return !hip && !cuda_fixed_family(); }

    [[nodiscard]] bool allow_width_dependent_trial(bool requested, std::string_view setting, std::ostream& out) const {
        if (!requested || !fixed_fast) return requested;
        profile::record_decline({std::string(setting), "on", width_trials ? "on" : "off", profile::DeclineOrigin::backend,
            hip ? "serve HIP FAST" : "serve CUDA FAST", width_trials
                ? "STRIX_FAST_WIDTH_TRIALS=1 overrides fixed FAST admission for qualification"
                : "the width-dependent arithmetic requires TURBO"}, out);
        return width_trials;
    }

    [[nodiscard]] lowprec::ExpertBatchDecodeCapability bind_expert_batch_decode(lowprec::ExpertBatchDecodeCapability capability,
        std::string_view setting, std::ostream& out) const {
        if (capability.includes_verify) return capability;
        return allow_width_dependent_trial(capability.min_rows != 0U, setting, out)
            ? capability : lowprec::ExpertBatchDecodeCapability{};
    }

    // Keep repeated prompt-profile lookups on the same admitted setting.
    [[nodiscard]] std::optional<profile::Lookup> bind_trial_environment(const profile::Lookup& source,
        const profile::Entry* selected, std::ostream& out) const {
        if (!selected || !selected->lever || selected->value == selected->lever->off || selected->value.empty() ||
            allow_width_dependent_trial(true, selected->lever->name, out))
            return std::nullopt;
        return [source, setting = std::string(selected->lever->env),
                off = std::string(selected->lever->off)](const char* key) {
            return setting == key ? off.c_str() : profile::environment(source, key);
        };
    }
};

}  // namespace strix::serve
