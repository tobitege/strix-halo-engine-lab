#pragma once

#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/short_first.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <span>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Which waiting short prompts share ONE device prefill pass.
//
// A short prompt's device prefill is mostly a fixed cost: one pass over the layers reads every weight matrix (and
// every routed expert it touches) whole however few rows it carries, plus one pair exchange per layer. N short
// prompts admitted together therefore pay that pass once instead of N times when their rows run as one group pass
// (rows concatenated, stateless work once over all rows, attention / caches / carries per member).
//
// The rule is pure scheduling over prompts that are ready now; it never holds a prompt to wait for company:
//   - the oldest waiting candidate is always in (a lone prompt runs exactly as today);
//   - the next candidates in arrival order join while the group stays within max_members, max_rows, the decode-gap
//     budget (a + b x summed rows <= gap_budget_ms) and the first member's route class; the first candidate that
//     does not fit ends the group (unless the cohort opts into bounded route lookahead);
//   - only short prompts (rows < short_rows) group; a longer first candidate runs alone.
// Exactness (R1): route_class is what the engine would select for that prompt ALONE (every row-count threshold
// evaluated on the member's own rows). The group pass runs with that class forced, never re-selected from the
// group's row total, so each member gets the kernels and bits of its solo run.
// The caller only offers candidates that may group: no prefix-cache resume, not mid-prefill.
namespace strix::serve {

struct GroupCandidate {
    std::uint64_t id = 0;            // the caller's handle (slot, request id)
    std::uint32_t rows = 0;          // prompt rows this prefill runs
    std::uint64_t arrival_seq = 0;   // admission order; candidates are passed oldest first
    std::uint32_t route_class = 0;   // engine route class for this prompt alone (R1)
    // provided embedding rows (an image prompt): a group pass carries only token ids today (no per-member embedding
    // frame nor resolution), so such a prompt runs alone and ends the company (kGroupImageDecline)
    bool image_rows = false;
    unsigned overtakes = 0;
};
inline constexpr const char* kGroupImageDecline = "image rows not supported in groups";

struct PrefillGroupCost {
    double a_ms = 0.0;   // fixed ms of one pass
    double b_ms = 0.0;   // ms per row
    double member_ms = 0.0;  // each member after the first
    [[nodiscard]] constexpr double ms(std::uint64_t rows, std::uint64_t members = 1U) const noexcept {
        return a_ms + b_ms * static_cast<double>(rows) +
            member_ms * static_cast<double>(members > 0U ? members - 1U : 0U);
    }
};

// A resident prompt group preserves the arithmetic of each member's solo prefill.
struct PrefillGroupFacts {
    bool emits_first_route = false;
    unsigned decode_rows = 0;
    bool lowbit_timing = false;
    bool compact_prompt_weights = false;
    bool integer_class = false;
    bool narrow_expert_image = false;
    bool narrow_expert_rows_invariant = false;
    bool draft_taps = false;
    bool iu4 = false;
    bool w4a4 = false;
    bool a4w4 = false;
    bool request_arithmetic_pending = false;
};

[[nodiscard]] constexpr const char* prefill_group_refusal(const PrefillGroupFacts& facts) noexcept {
    if (!facts.emits_first_route) return "held-back-route";
    if (facts.decode_rows < 2U) return "one-slot";
    if (facts.lowbit_timing) return "per-chunk-lowbit-arithmetic";
    if (facts.compact_prompt_weights) return "compact-prompt-weights";
    if (facts.integer_class || (!facts.request_arithmetic_pending && (facts.iu4 || facts.w4a4 || facts.a4w4)))
        return "integer-prefill-class";
    if (facts.narrow_expert_image && !facts.narrow_expert_rows_invariant) return "narrow-expert-image";
    if (facts.draft_taps) return "draft-taps";
    return nullptr;
}

// The tensor images a grouped prompt pass reads. A group call's height is the members' summed rows, so every image a
// prompt pass reads must give a row the same bits at each height up to the pass rows. A fixed head takes one route
// and one arithmetic at every height (ResidentHeadPolicy::fixed_int8, the wide verify identity's head contract); an
// attention image whose policy keeps BF16 prompt rows (ResidentAttentionWeightPolicy::use_tensor) is never read by a
// prompt pass. Every other bound image needs its own height-invariance proof.
struct PromptGroupTensorImages {
    bool head_bound = false;
    bool head_fixed = false;
    bool head_rows_invariant = false;
    bool attention_bound = false;
    bool attention_prompt_bf16 = false;
    bool attention_rows_invariant = false;
};

[[nodiscard]] constexpr bool prompt_group_tensor_rows_invariant(const PromptGroupTensorImages& images) noexcept {
    const bool head = !images.head_bound || images.head_fixed || images.head_rows_invariant;
    const bool attention = !images.attention_bound || images.attention_prompt_bf16 || images.attention_rows_invariant;
    return head && attention;
}

template<class Env>
[[nodiscard]] bool group_taps_refused(bool fallback, const char* bound_setting, Env env) {
    const char* generic = env("STRIX_SERVE_GROUP_TAPS_REFUSE");
    return envcfg::parse_flag(generic != nullptr ? generic : bound_setting, fallback);
}

[[nodiscard]] inline bool group_taps_refused(bool fallback, const char* bound_setting = nullptr) {
    return group_taps_refused(fallback, bound_setting, [](const char* name) { return envcfg::text(name); });
}

// The explicit draft-tap switch: -1 unset (the bound default decides), 1 refuse, 0 admit.
template <class Env>
[[nodiscard]] int group_taps_switch(Env env) {
    const char* value = env("STRIX_SERVE_GROUP_TAPS_REFUSE");
    if (value == nullptr) value = env("STRIX_INKLING_GROUP_TAPS_REFUSE");
    if (value == nullptr || *value == '\0') return -1;
    return envcfg::parse_flag(value, true) ? 1 : 0;
}

[[nodiscard]] inline int group_taps_switch() {
    return group_taps_switch([](const char* name) { return envcfg::text(name); });
}

// Default draft-tap refusal of a bound resident: the native prompt-group fixtures prove grouped tap rows,
// K/V, histories and DFlash proposals identical to solo on the BF16 tile route (CUDA --dflash/--paged/
// --slot0-taps) and on the HIP NVFP4 expert route (--taps on checkpoint/nvfp4/coda/
// iu4). The sliced route has no such fixture and keeps refusing (reason draft-taps).
[[nodiscard]] constexpr bool group_taps_default_refused(int explicit_switch, bool bound, bool sliced) noexcept {
    if (explicit_switch >= 0) return explicit_switch == 1;
    return !bound || sliced;
}

struct PrefillGroupArithmetic {
    std::uint32_t identity = 0;
    bool integer_class = false;
    bool fp8_attention = false;
};

inline constexpr std::uint32_t kGroupSoloShape = 1U;
inline constexpr std::uint32_t kGroupIntegerClass = 2U;
inline constexpr std::uint32_t kGroupFp8Attention = 4U;
inline constexpr std::uint32_t kResidentGroupRejected = kGroupSoloShape | kGroupIntegerClass | kGroupFp8Attention;

[[nodiscard]] constexpr std::uint32_t resident_prefill_group_route(std::uint32_t shape, bool sliced,
                                                                 PrefillGroupArithmetic arithmetic) noexcept {
    const auto rejected = (arithmetic.integer_class ? kGroupIntegerClass : 0U) |
        (!sliced && arithmetic.fp8_attention ? kGroupFp8Attention : 0U);
    return shape | rejected | (sliced ? arithmetic.identity << 3U : 0U);
}

[[nodiscard]] constexpr const char* resident_prefill_group_route_refusal(std::uint32_t route) noexcept {
    if ((route & kGroupIntegerClass) != 0U) return "integer-prefill-class";
    if ((route & kGroupFp8Attention) != 0U) return "fp8-attention-prefill-class";
    return "tight-prefill-rows";
}

// The literal auto arm opts in to new arithmetic/geometry bindings. Legacy aliases retain their behavior.
[[nodiscard]] inline bool prefill_group_auto_requested() {
    const auto* value = envcfg::lookup_unrecorded("STRIX_SERVE_PREFILL_GROUP");
    return value != nullptr && std::string_view(value) == "auto";
}

inline void report_prefill_group_opt_in_refusal(const char* reason, profile::DeclineOrigin origin) {
    if (profile::record_decline({"STRIX_SERVE_PREFILL_GROUP", "auto", "solo", origin, {}, reason}, std::cerr))
        std::fprintf(stderr, "strix-prefill-group/v1 members=1 reason=%s\n", reason);
}

inline void report_prefill_group_refusal(const char* reason, bool requested = false) {
    std::fprintf(stderr, "strix-prefill-group/v1 members=1 reason=%s\n", reason);
    if (requested || prefill_group_auto_requested())
        std::cerr << profile::decline_line({"STRIX_SERVE_PREFILL_GROUP", "auto", "solo", profile::DeclineOrigin::request,
                                            "phase=prefill", reason}) << '\n';
}

inline void report_prefill_group_dispatch(std::size_t members, std::size_t rows) {
    std::fprintf(stderr, "strix-prefill-group/v1 members=%zu rows=%zu passes=1 burst_rows=0 burst=0 reason=admitted\n",
        members, rows);
}

// Physical limits supplied by the execution owner, after resolving its options.
// local_rows bounds either rank: every member restarts window ownership at rank 0.
struct PrefillGroupCapacity {
    std::uint64_t members = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t rows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t member_rows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t windows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t local_rows = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t window_rows = 1;
    std::uint32_t split_class_mask = 0;
    std::uint32_t rejected_class_mask = 0;
    const char* reason = "eligible-routes-only";
    bool fast = false;  // the owner runs non-exact levers (a FAST profile): see qualify_fast
    // Sub-passes the executor can run for one admitted group. The scheduler accounts for the decode gap and
    // requested budget. The owner splits the members into sub-passes; `rows` still bounds the whole group.
    std::uint32_t passes = 1;
    // Scheduling window for a burst. The executor may split it into multiple passes.
    std::uint32_t burst_rows = 0;
    // A provisional burst window uses the existing burst admission switch.
    bool burst_requires_admission = false;
    // New bindings also require an explicit group setting before spending the cold burst window.
    bool burst_requires_group_request = false;
    const char* (*route_refusal)(std::uint32_t) = nullptr;
    // Keep an identity candidate available for the explicit A/B before native qualification.
    bool group_requires_request = false;
    // Both limits must be certified by the executor for one physical pass.
    // A zero field means that rolling prefill cannot dispatch a group here.
    std::uint64_t max_rows_per_pass = 0;
    std::uint64_t max_members_per_pass = 0;

    [[nodiscard]] static constexpr PrefillGroupCapacity refused(const char* why) noexcept {
        return {.members = 0U, .rows = 0U, .member_rows = 0U, .reason = why};
    }

    [[nodiscard]] constexpr PrefillGroupCapacity with_opt_in_burst(std::uint64_t offered_rows) const noexcept {
        auto capacity = *this;
        if (members >= 2U && member_rows != 0U) {
            capacity.burst_rows = static_cast<std::uint32_t>(
                std::min({offered_rows, rows, std::uint64_t{std::numeric_limits<std::uint32_t>::max()}}));
            capacity.burst_requires_admission = true;
            capacity.burst_requires_group_request = true;
        }
        return capacity;
    }

    [[nodiscard]] constexpr PrefillGroupCapacity qualify_fast(bool requested, bool qualified) const noexcept {
        auto capacity = *this;
        if (fast && !qualified && !requested && members >= 2U) {
            capacity.members = 0U;
            capacity.reason = "pending-group-fast-identity";
        }
        return capacity;
    }

    [[nodiscard]] constexpr PrefillGroupCapacity for_schedule(bool one_pass, bool admit_burst,
        bool requested_grouping = false, std::uint32_t policy_rows = std::numeric_limits<std::uint32_t>::max()) const noexcept {
        auto capacity = qualify_fast(requested_grouping, !group_requires_request);
        if (group_requires_request && capacity.members < 2U) return refused(capacity.reason);
        if (one_pass) capacity.passes = 1U;
        if (burst_requires_admission ? !admit_burst : one_pass) capacity.burst_rows = 0U;
        if (burst_requires_group_request)
            capacity.burst_rows = requested_grouping ? std::min(capacity.burst_rows, policy_rows) : 0U;
        return capacity;
    }

    // An unpriced decoding group with several admitted passes can use their physical row budget.
    // The usual single-pass path still shares one scheduler slice with decode.
    [[nodiscard]] constexpr std::uint64_t decoding_group_rows(std::uint64_t slice, std::uint32_t requested) const noexcept {
        return std::min<std::uint64_t>(requested, passes > 1U ? rows : std::min(rows, slice));
    }

    [[nodiscard]] constexpr PrefillGroupCapacity single_pass() const noexcept {
        auto capacity = *this;
        capacity.passes = 1U;
        capacity.rows = std::min(rows, max_rows_per_pass);
        capacity.members = capacity.rows == 0U ? 0U : std::min(members, max_members_per_pass);
        return capacity;
    }

    // Explicit one-pass burst bindings can fall back to their regular group
    // window. Record why the larger cold window was declined.
    [[nodiscard]] constexpr const char* burst_refusal(bool admit_burst, bool requested_grouping,
                                                       std::uint32_t policy_rows) const noexcept {
        if (!burst_requires_group_request || !requested_grouping) return nullptr;
        if (!admit_burst) return "burst-admission-off";
        if (std::min(burst_rows, policy_rows) < 2U) return "burst-row-budget";
        return nullptr;
    }

    [[nodiscard]] const char* candidate_refusal(std::uint32_t route) const noexcept {
        if (members < 2U || window_rows == 0U) return reason != nullptr ? reason : "backend-has-no-group-pass";
        if ((route & rejected_class_mask) != 0U)
            return route_refusal != nullptr ? route_refusal(route) : "rejected-prefill-route-class";
        return nullptr;
    }
    [[nodiscard]] bool accepts(std::uint32_t route) const noexcept { return candidate_refusal(route) == nullptr; }
    [[nodiscard]] std::uint64_t window_count(std::uint32_t n) const noexcept {
        return window_rows == 0U ? 0U : (std::uint64_t{n} + window_rows - 1U) / window_rows;
    }
    [[nodiscard]] std::uint64_t local_count(std::uint32_t n, std::uint32_t route) const noexcept {
        if ((route & split_class_mask) == 0U || window_rows == 0U) return n;
        const std::uint64_t pair = 2ULL * window_rows;
        return n / pair * window_rows + std::min<std::uint64_t>(n % pair, window_rows);
    }
};

// Some executors are invariant at a fixed padded shape, but only selected
// arithmetic forms preserve a member's bits when the aggregate widens that shape.
struct PrefillGroupRestriction {
    bool active;
    const char* reason;
};

[[nodiscard]] constexpr PrefillGroupCapacity padded_prefill_group_capacity(
    std::uint32_t members, std::uint32_t width, std::uint32_t fixed_rows, std::uint32_t alignment,
    std::uint32_t member_rows, std::span<const PrefillGroupRestriction> restrictions,
    std::span<const PrefillGroupRestriction> tall_restrictions) noexcept {
    for (const auto& restriction : restrictions)
        if (restriction.active) return PrefillGroupCapacity::refused(restriction.reason);
    if (alignment == 0U || width < fixed_rows || fixed_rows % alignment != 0U)
        return PrefillGroupCapacity::refused("prefill-block-capacity");
    if (member_rows <= fixed_rows)
        return {.members = members, .rows = fixed_rows, .member_rows = fixed_rows, .reason = "fixed-prefill-padding"};
    for (const auto& restriction : tall_restrictions)
        if (restriction.active) return PrefillGroupCapacity::refused(restriction.reason);
    const auto rows = width - width % alignment;
    if (rows <= fixed_rows) return PrefillGroupCapacity::refused("prefill-block-capacity");
    return {.members = members, .rows = rows, .member_rows = rows, .reason = "row-invariant-prefill"};
}

struct PrefillGroupPolicy {
    enum class Mode : std::uint8_t { automatic, off };
    static constexpr std::uint32_t kDefaultMaxMembers = 8;
    static constexpr std::uint32_t kDefaultMaxRows = 512;
    static constexpr std::uint32_t kDefaultShortRows = 64;

    Mode mode = Mode::automatic;
    std::uint32_t max_members = kDefaultMaxMembers;
    std::uint32_t max_rows = kDefaultMaxRows;      // summed rows of one group pass
    std::uint32_t short_rows = kDefaultShortRows;  // the family's short limit: only rows < short_rows group
    bool explicit_mode = false;                    // STRIX_SERVE_PREFILL_GROUP was set (auto or 0)
    bool explicit_rows = false;                    // STRIX_SERVE_PREFILL_GROUP_ROWS was set (sized_to_pass keeps it)
    std::uint32_t route_lookahead = 0;              // how many differently routed followers may be bypassed
    bool explicit_short_rows = false;
    bool explicit_members = false;

    [[nodiscard]] constexpr bool groups() const noexcept { return mode == Mode::automatic && max_members > 1U && short_rows > 1U; }
    [[nodiscard]] constexpr bool requested_grouping() const noexcept {
        return groups() && (explicit_mode || explicit_rows || explicit_short_rows || explicit_members);
    }
    [[nodiscard]] constexpr const char* name() const noexcept { return mode == Mode::off ? "off" : "auto"; }
    // One-pass burst (CohortConfig::burst_one_pass): while no lane decodes, waiting prompts may fill the executor's
    // certified physical pass (max_members_per_pass members, max_rows_per_pass rows) instead of the decode-side member
    // default: the fixed cost of a pass (every weight read once) is then paid once for the whole burst. The rows stay
    // within ONE physical pass (also where the executor offers several sub-passes); explicit _MEMBERS / _ROWS stay
    // binding; members never exceed the policy range. A capacity without one-pass limits keeps the policy.
    static constexpr std::uint32_t kBurstMaxMembers = 64;
    static constexpr std::uint32_t kBurstRouteLookahead = 4;  // differently routed prompts a burst may bypass
    [[nodiscard]] constexpr PrefillGroupPolicy widened_for_burst(const PrefillGroupCapacity& c) const noexcept {
        PrefillGroupPolicy p = *this;
        if (!groups() || c.max_members_per_pass < 2U || c.max_rows_per_pass < 2U) return p;
        if (!explicit_members)
            p.max_members = std::max(max_members, static_cast<std::uint32_t>(
                std::min<std::uint64_t>(c.max_members_per_pass, kBurstMaxMembers)));
        if (!explicit_rows)
            p.max_rows = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(c.max_rows_per_pass, std::numeric_limits<std::uint32_t>::max()));
        // A burst mixes route classes (a <= short-shape prompt among long ones): bypass a few differently routed
        // prompts instead of ending the group at the first one. Bypassed prompts are charged an overtake
        // (kMaxQueueOvertakes bounds the wait) and run in their own class's pass.
        p.route_lookahead = std::max(route_lookahead, kBurstRouteLookahead);
        return p;
    }
    [[nodiscard]] constexpr std::uint32_t storage_rows(std::uint32_t context) const noexcept {
        return groups() ? std::min({context, short_rows - 1U, max_rows}) : 0U;
    }
    // A single pass can admit two equal prompts up to half its width. An executor offering
    // multiple passes can advertise their aggregate width. Explicit limits take precedence.
    [[nodiscard]] constexpr PrefillGroupPolicy sized_to_pass(std::uint32_t pass_rows,
                                                             std::uint32_t passes = 1U) const noexcept {
        PrefillGroupPolicy p = *this;
        if (passes > 1U) {
            if (!p.explicit_rows)
                p.max_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    std::uint64_t{pass_rows} * passes, std::numeric_limits<std::uint32_t>::max()));
        } else if (pass_rows >= 2U && !p.explicit_rows) {
            p.max_rows = std::max(p.max_rows, pass_rows);
        }
        if (pass_rows >= 2U && !p.explicit_short_rows) p.short_rows = std::max(p.short_rows, pass_rows / 2U + 1U);
        return p;
    }
    [[nodiscard]] constexpr PrefillGroupPolicy sized_to_pass_if_requested(std::uint32_t rows) const noexcept {
        return requested_grouping() ? sized_to_pass(rows) : *this;
    }
    [[nodiscard]] static PrefillGroupPolicy from_process_env(Mode family_default = Mode::automatic,
                                                             std::uint32_t short_rows_limit = kDefaultShortRows) {
        return from_env([](const char* name) {
            const auto* value = envcfg::text(name);
            return std::string(value ? value : "");
        }, family_default, short_rows_limit);
    }

    [[nodiscard]] std::string describe() const {
        return std::string("prefill_group: ") + name() + " (members " + std::to_string(max_members) +
            ", rows " + std::to_string(max_rows) + ", short below " + std::to_string(short_rows) +
            "; " + (groups() ? "device eligibility/capacity pending" : "solo") + ")\n";
    }

    // STRIX_SERVE_PREFILL_GROUP = auto | 0 (off); STRIX_SERVE_PREFILL_GROUP_MEMBERS (2..64);
    // STRIX_SERVE_PREFILL_GROUP_ROWS and STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS (at least 1).
    // `env(name)` returns the value or an empty string. Family defaults apply when unset.
    template <class Env>
    [[nodiscard]] static PrefillGroupPolicy from_env(Env env, Mode family_default = Mode::automatic,
                                                     std::uint32_t short_rows_limit = kDefaultShortRows,
                                                     std::uint32_t member_limit = kDefaultMaxMembers) {
        PrefillGroupPolicy p;
        p.mode = family_default;
        p.short_rows = short_rows_limit;
        p.max_members = member_limit;
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP"); !s.empty()) {
            p.explicit_mode = true;
            if (s == "auto" || s == "1" || s == "on") p.mode = Mode::automatic;
            else if (s == "0" || s == "off") p.mode = Mode::off;
            else throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP is auto or 0, not '" + s + "'");
        }
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP_MEMBERS"); !s.empty()) {
            const long long v = std::stoll(s);
            if (v < 2 || v > 64) throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP_MEMBERS must be 2..64");
            p.max_members = static_cast<std::uint32_t>(v);
            p.explicit_members = true;
        }
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP_ROWS"); !s.empty()) {
            const long long v = std::stoll(s);
            if (v < 1 || v > (1LL << 30)) throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP_ROWS must be at least 1");
            p.max_rows = static_cast<std::uint32_t>(v);
            p.explicit_rows = true;
        }
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS"); !s.empty()) {
            std::size_t end = 0;
            const long long v = std::stoll(s, &end);
            if (end != s.size() || v < 1 || v > (1LL << 30))
                throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS must be in 1..1073741824");
            p.short_rows = static_cast<std::uint32_t>(v);
            p.explicit_short_rows = true;
        }
        return p;
    }
};

inline void report_prefill_group(const PrefillGroupPolicy& policy, const PrefillGroupCapacity& capacity,
                                 std::uint64_t slots, bool burst = false) {
    const auto members = std::min<std::uint64_t>({capacity.members, policy.max_members, slots});
    const auto rows = std::min<std::uint64_t>(capacity.rows, policy.max_rows);
    const char* reason = capacity.reason != nullptr ? capacity.reason : "backend-has-no-group-pass";
    if (!policy.groups()) reason = "policy-solo";
    else if (capacity.members != 0U && slots < 2U) reason = "one-slot";
    else if (capacity.members >= 2U && (rows < 2U || capacity.member_rows == 0U)) reason = "group-row-budget";
    const bool grouped = policy.groups() && members >= 2U && rows >= 2U && capacity.member_rows != 0U;
    if (!grouped && policy.requested_grouping())
        profile::record_decline({"STRIX_SERVE_PREFILL_GROUP", "auto", "solo", profile::DeclineOrigin::backend,
                                 "phase=prefill", reason}, std::cerr);
    std::fprintf(stderr,
        "strix-prefill-group/v1 members=%llu rows=%llu passes=%u burst_rows=%u burst=%u reason=%s\n",
        static_cast<unsigned long long>(grouped ? members : std::min<std::uint64_t>(members, 1U)),
        static_cast<unsigned long long>(grouped ? rows : 0U), capacity.passes,
        grouped ? capacity.burst_rows : 0U, static_cast<unsigned>(grouped && burst), reason);
}

// Serial service routes have no cohort constructor to publish capability refusals.
inline void report_serial_prefill_group(const PrefillGroupPolicy& policy, std::uint32_t slots, const char* reason) {
    const bool burst = env_flag_default_off("STRIX_SERVE_BURST_ADMISSION");
    if (policy.explicit_mode || policy.requested_grouping() || burst)
        report_prefill_group(policy, PrefillGroupCapacity::refused(reason), slots);
    if (burst)
        profile::record_decline({"STRIX_SERVE_BURST_ADMISSION", "1", "0", profile::DeclineOrigin::backend,
                                 "phase=prefill", reason}, std::cerr);
}

// FAST qualification of a family's group pass (the identity fixture "every member of a FAST group == its solo FAST run",
// logits and state on every rank, passed on the family's nodes = fast_qualified). Until then a FAST capacity groups only
// under an explicit STRIX_SERVE_PREFILL_GROUP=auto and otherwise reports pending-group-fast-identity; an explicit 0 always
// wins. Exact capacities are unchanged. A capacity whose own arms are still pending (group_requires_request) is
// unqualified whatever the family's value, as in for_schedule.
[[nodiscard]] inline PrefillGroupCapacity qualify_fast(PrefillGroupCapacity cap, const PrefillGroupPolicy& policy, bool fast_qualified) noexcept {
    return cap.qualify_fast(policy.explicit_mode, fast_qualified && !cap.group_requires_request);
}
// Accumulates one pass without changing any member's solo row count or route. Owners with already
// sliced prompts can use the same fit rule while walking their chosen admission order.
class PrefillGroupBudget {
public:
    PrefillGroupBudget() = default;
    PrefillGroupBudget(const GroupCandidate& first, const PrefillGroupCapacity& capacity)
        : rows_(first.rows), windows_(capacity.window_count(first.rows)),
          local_rows_(capacity.local_count(first.rows, first.route_class)), route_(first.route_class), members_(1),
          groupable_(!first.image_rows && first.rows != 0U && first.rows <= capacity.member_rows &&
                     capacity.accepts(first.route_class)) {}

    bool try_join(const GroupCandidate& member, const PrefillGroupCapacity& capacity,
                  const PrefillGroupCost& cost = {}, double gap_ms = std::numeric_limits<double>::infinity(),
                  const char** refusal = nullptr) {
        if (refusal != nullptr) *refusal = nullptr;
        const auto reject = [refusal](const char* why) {
            if (refusal != nullptr) *refusal = why;
            return false;
        };
        if (members_ == 0U) return false;  // no current pass
        if (!groupable_) return reject("unqualified-prefill-member");
        if (members_ >= capacity.members) return reject("group-member-budget");
        if (member.image_rows) return reject(kGroupImageDecline);
        if (member.rows == 0U || member.rows > capacity.member_rows) return reject("prefill-member-row-budget");
        if (member.route_class != route_) return reject("prefill-route-class-mismatch");
        const auto rows = rows_ + member.rows;
        const auto windows = windows_ + capacity.window_count(member.rows);
        const auto local_rows = local_rows_ + capacity.local_count(member.rows, member.route_class);
        if (rows > capacity.rows || windows > capacity.windows || local_rows > capacity.local_rows)
            return reject("group-row-budget");
        if (!(cost.ms(rows, members_ + 1U) <= gap_ms)) return reject("decode-gap-budget");
        rows_ = rows;
        windows_ = windows;
        local_rows_ = local_rows;
        ++members_;
        return true;
    }

private:
    std::uint64_t rows_ = 0, windows_ = 0, local_rows_ = 0;
    std::uint32_t route_ = 0, members_ = 0;
    bool groupable_ = false;
};

[[nodiscard]] inline const char* prefill_group_member_refusal(const GroupCandidate& member,
        const PrefillGroupPolicy& policy, const PrefillGroupCapacity& capacity) {
    if (member.image_rows) return kGroupImageDecline;
    if (member.rows == 0U) return "empty-prefill-member";
    if (const char* why = capacity.candidate_refusal(member.route_class)) return why;
    if (member.rows >= policy.short_rows) return "short-row-limit";
    if (member.rows > capacity.member_rows) return "member-row-capacity";
    return nullptr;
}

// Members of the next prefill pass, as candidate ids in arrival order (empty only when there is no candidate).
//   candidates     prompts ready for their prefill now, oldest first (strictly increasing arrival_seq)
//   cost           the family's measured pass cost
//   gap_budget_ms  decode-gap budget left for this pass (the admit-first gap); +infinity when nothing decodes.
//                  It only limits company: the oldest prompt runs even when it alone exceeds the budget.
inline const char* plan_prefill_group(std::span<const GroupCandidate> candidates, const PrefillGroupPolicy& policy,
                                      const PrefillGroupCost& cost, double gap_budget_ms, const PrefillGroupCapacity& capacity,
                                      std::vector<std::uint64_t>& ids, std::uint32_t packing_lookahead = 0U) {
    ids.clear();
    if (candidates.empty()) return nullptr;
    for (std::size_t i = 1; i < candidates.size(); ++i)
        if (candidates[i].arrival_seq <= candidates[i - 1].arrival_seq)
            throw std::invalid_argument("plan_prefill_group: candidates must be oldest first");
    const GroupCandidate& first = candidates.front();
    ids.push_back(first.id);
    if (!policy.groups()) return "policy-solo";
    const auto member_refusal = [&](const GroupCandidate& member) {
        return prefill_group_member_refusal(member, policy, capacity);
    };
    if (const char* why = member_refusal(first)) return why;
    auto limit = capacity;
    limit.members = std::min<std::uint64_t>(policy.max_members, capacity.members);
    limit.rows = std::min<std::uint64_t>(policy.max_rows, capacity.rows);
    PrefillGroupBudget budget(first, limit);
    std::uint32_t bypassed = 0;
    std::uint32_t skipped = 0;
    const char* refusal = nullptr;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const GroupCandidate& c = candidates[i];
        if (ids.size() >= limit.members) break;
        // A different route can be bypassed even if that route itself must run alone.
        if (c.image_rows || c.rows == 0U || c.rows >= policy.short_rows || c.rows > capacity.member_rows) {
            refusal = member_refusal(c);
            break;
        }
        if (c.route_class != first.route_class) {
            refusal = capacity.candidate_refusal(c.route_class);
            if (refusal == nullptr) refusal = "prefill-route-class-mismatch";
            if (bypassed == policy.route_lookahead || c.overtakes >= kMaxQueueOvertakes) break;
            ++bypassed;
            continue;
        }
        if (!budget.try_join(c, limit, cost, gap_budget_ms)) {
            refusal = "group-pass-budget";
            if (skipped == packing_lookahead || c.overtakes >= kMaxQueueOvertakes) break;
            ++skipped;
            continue;
        }
        ids.push_back(c.id);
    }
    return ids.size() == 1U ? refusal : nullptr;
}

[[nodiscard]] inline std::vector<std::uint64_t> plan_prefill_group(std::span<const GroupCandidate> candidates,
                                                                 const PrefillGroupPolicy& policy,
                                                                 const PrefillGroupCost& cost, double gap_budget_ms,
                                                                 const PrefillGroupCapacity& capacity = {}) {
    std::vector<std::uint64_t> ids;
    plan_prefill_group(candidates, policy, cost, gap_budget_ms, capacity, ids);
    return ids;
}

// The pair's common group limits. Each rank resolves its own policy (environment) and capacity (its device prefill's
// storage and options); the leader sends whole groups that the follower must hold. Both ranks exchange
// prefill_group_words() once after building their prefill, and the leader plans with agree_prefill_group(): the
// minimum of both (scheduling only: a smaller group never changes a member's bits), off when either is off.
inline constexpr std::size_t kPrefillGroupWords = 12;
[[nodiscard]] inline std::array<std::uint64_t, kPrefillGroupWords> prefill_group_words(const PrefillGroupPolicy& p,
                                                                                     const PrefillGroupCapacity& c) noexcept {
    return {p.mode == PrefillGroupPolicy::Mode::automatic ? 1U : 0U, p.max_members, p.max_rows, p.short_rows,
            c.members, c.rows, c.member_rows, c.windows, c.local_rows, c.window_rows, c.split_class_mask,
            c.rejected_class_mask};
}
struct PrefillGroupAgreement {
    PrefillGroupPolicy policy;
    PrefillGroupCapacity capacity;
};
[[nodiscard]] inline PrefillGroupAgreement agree_prefill_group(const PrefillGroupPolicy& p, const PrefillGroupCapacity& c,
                                                               const std::array<std::uint64_t, kPrefillGroupWords>& peer) noexcept {
    const auto u32 = [](std::uint64_t v) { return static_cast<std::uint32_t>(std::min<std::uint64_t>(v, std::numeric_limits<std::uint32_t>::max())); };
    PrefillGroupAgreement r{p, c};
    if (peer[0] == 0U) r.policy.mode = PrefillGroupPolicy::Mode::off;
    r.policy.max_members = std::min(p.max_members, u32(peer[1]));
    r.policy.max_rows = std::min(p.max_rows, u32(peer[2]));
    r.policy.short_rows = std::min(p.short_rows, u32(peer[3]));
    auto& k = r.capacity;
    k.members = std::min(c.members, peer[4]);
    k.rows = std::min(c.rows, peer[5]);
    k.member_rows = std::min(c.member_rows, peer[6]);
    k.windows = std::min(c.windows, peer[7]);
    k.local_rows = std::min(c.local_rows, peer[8]);
    k.split_class_mask = c.split_class_mask & u32(peer[10]);    // split only where both split: a larger local count
    k.rejected_class_mask = c.rejected_class_mask | u32(peer[11]);
    if (peer[9] != c.window_rows) k.members = 0U, k.reason = "window-rows-differ-between-ranks";
    else if (c.members >= 2U && peer[4] < 2U) k.reason = "peer-capacity";
    else if (k.members < c.members || k.rows < c.rows || k.member_rows < c.member_rows || k.windows < c.windows ||
             k.local_rows < c.local_rows || k.rejected_class_mask != c.rejected_class_mask ||
             k.split_class_mask != c.split_class_mask) k.reason = "pair-minimum";
    return r;
}

// ids are indices in the original arrival-ordered waiting queue. The selector
// already charged ids[0]; charge each actual companion, excluding selected owners.
template <class Container, class Skips>
void limit_prefill_overtakes(std::vector<std::uint64_t>& ids, Container& waiting, Skips skips) {
    for (std::size_t n = 1; n < ids.size(); ++n) {
        const auto selected = [&](std::size_t i) {
            return std::find(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n), i) !=
                   ids.begin() + static_cast<std::ptrdiff_t>(n);
        };
        for (std::size_t i = 0; i < ids[n]; ++i)
            if (!selected(i) && skips(waiting[i]) >= kMaxQueueOvertakes) {
                ids.resize(n);
                return;
            }
        for (std::size_t i = 0; i < ids[n]; ++i)
            if (!selected(i)) ++skips(waiting[i]);
    }
}

// One member of a grouped whole-prompt call (CohortBackend::prefill_group) that did not end with its pending row and
// decode runtime. A member's own exception is kept only in its retired result (an engine retires the member and goes
// on with the others), so the call's error must carry it: otherwise the request error says only that some member failed.
struct GroupMemberFailure {
    std::size_t lane = 0;
    bool retired = false;          // the engine retired the member (its prompt raised)
    bool runtime = false;          // the member has its decode runtime
    bool pending = false;          // the member holds its pending row
    std::string_view finish;       // the member's recorded finish (empty: none)
    std::string_view error;        // the member's recorded error text (empty: none)
};
// "cohort lane group: a member's prompt failed" (the incumbent text, kept as the prefix) followed by the failed count
// and, for the first failed member, its lane, state and own finish/error.
[[nodiscard]] inline std::string group_member_failure_message(std::span<const GroupMemberFailure> failed,
                                                              std::size_t members) {
    std::string out = "cohort lane group: a member's prompt failed";
    if (failed.empty()) return out;
    const auto& f = failed.front();
    out += " (" + std::to_string(failed.size()) + " of " + std::to_string(members) + "; lane " + std::to_string(f.lane) + ":";
    if (f.retired) out += " retired";
    if (!f.runtime) out += " no-runtime";
    if (!f.pending) out += " no-pending-row";
    if (!f.finish.empty()) out += " finish=" + std::string(f.finish);
    out += " error=";
    out += f.error.empty() ? std::string_view("none-recorded") : f.error;
    out += ")";
    return out;
}

}  // namespace strix::serve
