#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/mtp/mtp_confidence_depth.hpp"
#include "strix/spec/mtp/mtp_deferred_default.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::spec {

struct MtpDepthPolicy {
    std::uint32_t fixed_depth = 0;

    [[nodiscard]] constexpr bool fixed() const noexcept { return fixed_depth != 0; }

    [[nodiscard]] constexpr std::uint32_t cap(std::uint32_t limit) const noexcept {
        return fixed() ? std::min(fixed_depth, limit) : limit;
    }

    [[nodiscard]] constexpr bool needs_step_reply(std::uint32_t submitted, std::uint32_t depth,
                                                  bool has_cut) const noexcept {
        return !fixed() && submitted < depth && has_cut;
    }
};

inline constexpr char mtp_depth_policy_env[] = "STRIX_MTP_DEPTH_POLICY";

// The draft depth the production bundle passes for a target with a default depth cap (0: keep the bundle's
// depth and window set). An explicit STRIX_MTP_PROFILE_DRAFT_DEPTH=1..7 wins on every target (an uncapped one too: it
// is the off switch of an uncapped default) and =adaptive drops the cap; otherwise
// a fixed depth policy replaces the target default, so fixed:N alone drafts N tokens instead of being clipped to the
// target's capped default by MtpDepthPolicy::cap. The window holds depth+1 rows, so depth stops at 7 (8 rows).
// served_cohorts (the HTTP server): the capped default is a single-request choice; a served command keeps the bundle's
// depth and its 2/4/8-row window set, which the batched HTTP route requires (without it the server falls back to one
// request at a time and an explicit --http-batch is refused). The cohort decoder prices the rows per live lane itself.
// An explicit profile depth or fixed policy still wins there.
[[nodiscard]] constexpr std::uint32_t bundle_draft_depth(std::uint32_t target_default, bool profile_adaptive,
                                                         std::uint32_t profile_depth, MtpDepthPolicy policy,
                                                         bool served_cohorts = false) noexcept {
    if (profile_depth) return profile_depth;
    if (!target_default || profile_adaptive) return 0;
    if (policy.fixed()) return std::min<std::uint32_t>(policy.fixed_depth, 7U);
    if (served_cohorts) return 0;
    return target_default;
}

// A bundle depth d verifies in one window of the shared 2/4/8-row set: the smallest window holding d+1 rows. The
// verifier admits a window only when the draft fills it (candidate depth >= rows - 1, the MTP option parser), so the
// depth the bundle passes is that window's capacity: 1, 3 or 7. Depths 2, 4..6 round up to it; passing them as they
// are left the window unfilled and the whole request fell back to serial decode.
[[nodiscard]] constexpr std::uint32_t fixed_depth_window_rows(std::uint32_t depth) noexcept {
    return depth + 1U <= 2U ? 2U : depth + 1U <= 4U ? 4U : 8U;
}
[[nodiscard]] constexpr std::uint32_t fixed_depth_admitted(std::uint32_t depth) noexcept {
    return depth ? fixed_depth_window_rows(depth) - 1U : 0U;
}

// Default of STRIX_MTP_DEVICE_HANDOFF: ON (measured, g32f Q4_K EXACT C1 MTP 256 tokens, adaptive depth, ids identical),
// OFF under YaRN. With the reconciliation's teacher rows left queued behind the next draft chain (same launches, same
// stream order) a cycle's host waits are the chain finish and the verify window only. The depth policy does not
// change it. An explicit STRIX_MTP_DEVICE_HANDOFF=0|1 still wins.
[[nodiscard]] constexpr bool device_handoff_default(MtpDepthPolicy, bool rotary_yarn = false) noexcept {
    return mtp_deferred_default_on(rotary_yarn);
}

[[nodiscard]] inline MtpDepthPolicy parse_mtp_depth_policy(std::string_view value) {
    if (value.empty() || value == "adaptive") return {};
    constexpr std::string_view prefix = "fixed:";
    if (value.starts_with(prefix) && value.size() == prefix.size() + 1U &&
        value.back() >= '1' && value.back() <= '8')
        return {static_cast<std::uint32_t>(value.back() - '0')};
    throw std::invalid_argument(std::string(mtp_depth_policy_env) + "=" + std::string(value) +
                                ": expected adaptive or fixed:1 through fixed:8");
}

[[nodiscard]] inline MtpDepthPolicy configured_mtp_depth_policy() {
    static const auto policy = [] {
        const char* raw = envcfg::lookup_unrecorded(mtp_depth_policy_env);
        const auto result = parse_mtp_depth_policy(raw ? raw : "");
        envcfg::record(mtp_depth_policy_env, raw, result.fixed() ? raw : "adaptive");
        return result;
    }();
    return policy;
}

// Draft readback diagnostics that a fixed greedy chain cannot serve: the runner-up logits copy of the
// draft head (records_runner_up) and the per-stage batch comparison. The predicates are the runtime's own.
inline constexpr char mtp_draft_top2_env[] = "STRIX_MTP_DRAFT_TOP2";
inline constexpr char mtp_draft_batch_verify_env[] = "STRIX_MTP_DRAFT_BATCH_VERIFY";

[[nodiscard]] constexpr bool mtp_draft_top2_requested(const char* raw) noexcept {
    return raw != nullptr && raw[0] != '0';
}

[[nodiscard]] constexpr bool mtp_draft_batch_verify_requested(const char* raw) noexcept {
    return raw != nullptr && (raw[0] == '1' || raw[0] == '2');
}

// Startup admission of the depth policy: a fixed policy refuses each requested readback diagnostic and the
// message names every explicit value, so CLI and HTTP fail before device work instead of in the first cycle.
inline void require_mtp_depth_policy_admissible(MtpDepthPolicy policy, const char* top2_raw,
                                                const char* batch_verify_raw) {
    if (!policy.fixed()) return;
    std::string refused;
    const auto add = [&](const char* name, const char* raw) {
        refused += std::string(refused.empty() ? "" : ", ") + name + "=" + raw;
    };
    if (mtp_draft_top2_requested(top2_raw)) add(mtp_draft_top2_env, top2_raw);
    if (mtp_draft_batch_verify_requested(batch_verify_raw)) add(mtp_draft_batch_verify_env, batch_verify_raw);
    if (refused.empty()) return;
    throw std::invalid_argument(std::string(mtp_depth_policy_env) + "=fixed:" +
                                std::to_string(policy.fixed_depth) +
                                " excludes the draft readback diagnostics " + refused +
                                ": unset them or use " + mtp_depth_policy_env + "=adaptive");
}

inline void validate_configured_mtp_depth_policy() {
    require_mtp_depth_policy_admissible(configured_mtp_depth_policy(),
                                        envcfg::lookup_unrecorded(mtp_draft_top2_env),
                                        envcfg::lookup_unrecorded(mtp_draft_batch_verify_env));
}

// Step bookkeeping of one draft chain, shared by the HIP runtime and its host fixture.
struct MtpDraftChainSteps {
    MtpDepthPolicy policy;
    std::uint32_t requested = 0, depth = 0, k = 0;
    bool stop = false;
};

// After step k of the chain: wait_step(k) runs only when a cut can still stop the chain there (never for a
// fixed policy, never after the last requested step); keep_step(k) then applies the cut, false stops the
// chain at depth k + 1. Returns whether another step follows.
template <class WaitStep, class KeepStep>
[[nodiscard]] bool mtp_draft_chain_after_step(MtpDraftChainSteps& steps, bool has_cut, WaitStep&& wait_step,
                                              KeepStep&& keep_step) {
    const auto k = steps.k++;
    if (steps.policy.needs_step_reply(k + 1U, steps.requested, has_cut)) {
        wait_step(k);
        if (!keep_step(k)) {
            steps.depth = k + 1U;
            steps.stop = true;
            return false;
        }
    }
    return steps.k < steps.requested;
}

}  // namespace strix::spec
