// Host test of the composed full-depth speculative round switch (STRIX_SERVE_FIXED_ROUND): resolution per tier and
// backend, the receipt, the implied defaults of the composed switches with explicit 0/1 winning, the wide plan, the
// arms ("1" composed, "shape"), the fixed shape capture with its invalid forms, and the shared accept / commit of a
// captured round (null, partial and full prefixes; fixed and narrow rounds commit the same plain greedy ids).
#include "strix/profile/tensor_weights.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/fixed_spec_round.hpp"
#include "strix/serve/resident_arithmetic.hpp"
#include "strix/serve/resident_decode_step.hpp"
#include "strix/serve/resident_head_policy.hpp"
#include "strix/serve/speculative_replay.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using strix::profile::Name;
using strix::serve::FixedSpecRound;
using strix::serve::ImpliedSwitch;
using strix::serve::WideVerifyPlan;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void resolution() {
    static_assert(FixedSpecRound::resolve(true, Name::fast, false).active);
    static_assert(FixedSpecRound::resolve(true, Name::turbo, false).active);
    static_assert(!FixedSpecRound::resolve(true, Name::standard, false).active, "EXACT never composes");
    static_assert(!FixedSpecRound::resolve(true, Name::quality, false).active);
    static_assert(!FixedSpecRound::resolve(true, Name::fast, true).active, "HIP declines");
    static_assert(!FixedSpecRound::resolve(false, Name::fast, false).active);
    static_assert(FixedSpecRound::depth == WideVerifyPlan::max_drafts);
    static_assert(FixedSpecRound::lane_rows * WideVerifyPlan::max_lanes == WideVerifyPlan::max_rows);
    require(std::string(FixedSpecRound::resolve(true, Name::fast, true).reason) == "hip-priced-wide-round-slower",
            "HIP reason");
    require(std::string(FixedSpecRound::resolve(true, Name::standard, false).reason) == "requires-fast-or-turbo",
            "EXACT reason");
    require(std::string(FixedSpecRound::resolve(false, Name::fast, false).reason) == "unset", "unset reason");
    // The MoE regime table: where the packed image wins at the configured lanes the round stays off.
    static_assert(!FixedSpecRound::resolve(true, Name::fast, false, false).active, "packed regime declines");
    static_assert(FixedSpecRound::resolve(true, Name::fast, false, true).active);
    require(std::string(FixedSpecRound::resolve(true, Name::fast, false, false).reason) == "moe-regime-packed",
            "regime reason");
    require(std::string(FixedSpecRound::resolve(true, Name::fast, true, false).reason) == "hip-priced-wide-round-slower",
            "HIP reason first");
}

void regime() {
    using Policy = strix::serve::ResidentArithmeticPolicy;
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    // The round binds the grouped image at every configured width (rf_widespec6): its wide verify is the grouped pass.
    require(Policy::fixed_round_grouped_regime(1U) && Policy::fixed_round_grouped_regime(8U) &&
            Policy::fixed_round_grouped_regime(16U) && Policy::fixed_round_grouped_regime(64U),
            "round grouped at 1, 8, 16 and 64 lanes");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "1");
    require(Policy::fixed_round_grouped_regime(8U), "explicit grouped 1 keeps the round at 8 lanes");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "0");
    require(!Policy::fixed_round_grouped_regime(64U) && !Policy::fixed_round_grouped_regime(8U),
            "explicit grouped 0 keeps the round off");
    std::ostringstream out;
    (void)FixedSpecRound::bind(true, Name::fast, false, &out, Policy::fixed_round_grouped_regime(8U));
    require(contains(out.str(), "strix-fixed-round/v2 state=off reason=moe-regime-packed") && !FixedSpecRound::active(),
            "explicit grouped 0: the round stays off");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    std::ostringstream on;
    (void)FixedSpecRound::bind(true, Name::fast, false, &on, Policy::fixed_round_grouped_regime(8U));
    require(contains(on.str(), "strix-fixed-round/v2 state=on reason=none") && FixedSpecRound::active(),
            "C8 receipt: the round is on");
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
}

void receipts() {
    std::ostringstream out;
    (void)FixedSpecRound::bind(true, Name::fast, false, &out);
    const auto on = out.str();
    require(contains(on, "strix-fixed-round/v2 state=on reason=none backend=cuda tier=fast depth=7 lane_rows=8 "
                         "implies=wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,"
                         "resident-decode-step,fixed-tensor-head\n"), "on receipt");
    std::ostringstream hip;
    (void)FixedSpecRound::bind(true, Name::fast, true, &hip);
    require(contains(hip.str(), "state=off reason=hip-priced-wide-round-slower backend=hip") &&
            contains(hip.str(), "implies=none"), "hip receipt");
    std::ostringstream unset;
    (void)FixedSpecRound::bind(false, Name::fast, false, &unset);
    require(unset.str().empty(), "no receipt when the switch is unset");
    require(!FixedSpecRound::active(), "unset binds inactive");
}

void wide_verify_admission() {
    namespace profile = strix::profile;
    using strix::lowprec::TensorActivationPolicy;
    using strix::lowprec::TensorWeight;
    using strix::serve::FixedRoundArm;
    using strix::serve::ResidentDecodeStepPlan;
    using strix::serve::ResidentHeadPolicy;
    constexpr profile::TensorWeightLevers levers{"head", "attention", "draft", "a8"};
    constexpr auto lever = profile::tensor_head_lever("head", "TEST_HEAD", "head-a16", "head-w8a8", {});
    profile::Resolution profile_result;
    profile_result.profile = Name::turbo;
    auto& head_entry = profile_result.entries.emplace_back();
    head_entry.lever = &lever;
    head_entry.value = "1";
    set_env("STRIX_CUDA_TENSOR_HEAD_ALL_ROWS", nullptr);
    (void)FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, false, nullptr);
    const profile::Lookup no_explicit_step = [](const char*) -> const char* { return nullptr; };
    const auto step = ResidentDecodeStepPlan::resolve(Name::turbo, true, no_explicit_step, true);
    const auto shaped_step = ResidentDecodeStepPlan::resolve(Name::turbo, true, no_explicit_step);
    require(!shaped_step.enabled && shaped_step.allows_shaped_round(), "shape uses its own graph without the step");
    auto disabled_graph = step;
    disabled_graph.graphs = false;
    require(!disabled_graph.allows_shaped_round(), "shape respects explicit step graph opt-out");
    const auto head_policy = [&](const profile::Lookup& source = {}) {
        const auto weights = profile::resolve_tensor_weights(profile_result, levers, {.head = TensorWeight::int8_row},
                                                             false, source);
        return ResidentHeadPolicy{weights.head, true, weights.cuda_head_all_rows, weights.head_activation};
    };
    const auto banded = head_policy();
    require(step.enabled && step.fixed_round_head && banded.activation == TensorActivationPolicy::by_rows &&
            !banded.fixed_int8() && !step.wide_verify_identity(banded.fixed_int8()),
            "TURBO tensor head=1 resolves to a row band and cannot admit the composed wide verify");
    using strix::serve::ResidentHeadChoice;
    require(banded.supports_wide_round(true) && !banded.supports_wide_round(false),
            "the full CUDA band is admitted for shape only");
    require(banded.choose(16U) == ResidentHeadChoice::w8a16 &&
            banded.choose(64U) == ResidentHeadChoice::w8a8 && banded.choose(512U) == ResidentHeadChoice::w8a8,
            "short W8A16 and wide W8A8 use the existing row band");
    require(banded.same_nonempty_route(40U, 64U) && !banded.same_nonempty_route(16U, 32U),
            "padding must stay within the live head's band");
    const profile::Lookup all_rows = [](const char* key) -> const char* {
        return std::string_view(key) == profile::kCudaTensorHeadAllRows ? "1" : nullptr;
    };
    profile_result.profile = Name::fast;
    require(head_policy().choose(64U) == ResidentHeadChoice::w8a16 &&
            head_policy(all_rows).choose(64U) == ResidentHeadChoice::w8a8, "FAST can bind the full row band");
    profile_result.profile = Name::turbo;
    std::ostringstream declined;
    FixedSpecRound::admit_wide_verify(0U, declined);
    require(!FixedSpecRound::active() && !FixedSpecRound::shape_guard() && !FixedSpecRound::implied(Name::turbo) &&
            contains(declined.str(), "state=off reason=wide-verify-unavailable") &&
            contains(declined.str(), "implies=none") && !contains(declined.str(), "state=on"),
            "zero admitted rows disable the shape arm and its runtime defaults");

    head_entry.value = "w8a8";
    require(head_policy().fixed_int8() && step.wide_verify_identity(head_policy().fixed_int8()),
            "a fixed tensor head satisfies the CUDA identity with the same step");
    (void)FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, false, nullptr);
    std::ostringstream admitted;
    FixedSpecRound::admit_wide_verify(2U * FixedSpecRound::lane_rows, admitted);
    require(FixedSpecRound::active() && FixedSpecRound::shape_guard() && contains(admitted.str(), "state=on reason=none"),
            "an admitted two-lane wide plan keeps the shape arm");
    (void)FixedSpecRound::bind(true, Name::standard, false, nullptr);
    std::ostringstream exact;
    FixedSpecRound::admit_wide_verify(0U, exact);
    require(contains(exact.str(), "state=off reason=requires-fast-or-turbo"), "admission preserves the EXACT decline");
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
}

void implied_defaults() {
    // An unbound or inactive process keeps every composed default off.
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    require(!FixedSpecRound::implied(Name::fast), "inactive implies nothing");

    set_env("STRIX_TEST_FIXED_ROUND_UNSET", nullptr);
    set_env("STRIX_TEST_FIXED_ROUND_ZERO", "0");
    set_env("STRIX_TEST_FIXED_ROUND_ONE", "1");
    const ImpliedSwitch unset("STRIX_TEST_FIXED_ROUND_UNSET");
    const ImpliedSwitch zero("STRIX_TEST_FIXED_ROUND_ZERO");
    const ImpliedSwitch one("STRIX_TEST_FIXED_ROUND_ONE");
    require(!unset.value(false) && unset.value(true), "unset follows the implied default");
    require(!zero.value(false) && !zero.value(true), "explicit 0 wins");
    require(one.value(false) && one.value(true), "explicit 1 wins");

    // Active CUDA FAST: the composed defaults turn on; the tier of the bind is the only tier implied.
    (void)FixedSpecRound::bind(true, Name::fast, false, nullptr);
    require(FixedSpecRound::implied(Name::fast) && !FixedSpecRound::implied(Name::standard) &&
            !FixedSpecRound::implied(Name::turbo), "implied only for the bound tier");

    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    require(strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "grouped MoE default on");
    {
        // The image is bound once at weight load from the mode (rf_gmoe3): under the fixed round the unset switch
        // requests it at every regime, one lane included.
        using Policy = strix::serve::ResidentArithmeticPolicy;
        const bool requested = Policy::cuda_fixed_grouped_requested(Policy::cuda_fixed_grouped_mode(),
                                                                    Policy::ServedMoeRegime{});
        require(requested && Policy::bound(Name::fast, false, requested).cuda_fixed_grouped,
                "CUDA FAST binds the fixed grouped image");
        require(!Policy::bound(Name::fast, true, requested).cuda_fixed_grouped, "HIP never takes the CUDA image");
    }
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "0");
    require(!strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "explicit grouped 0 wins");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);

    set_env("STRIX_SERVE_SPECULATIVE_REPLAY", nullptr);
    require(strix::serve::speculative_replay_requested(), "replay default on");
    require(strix::serve::speculative_replay_enabled(Name::fast), "replay on for the bound FAST tier");
    require(!strix::serve::speculative_replay_enabled(Name::standard), "replay never on EXACT");

    set_env("STRIX_SERVE_WIDE_VERIFY", nullptr);
    const WideVerifyPlan::Admission admitted{true, true, true, true, true, 64U};
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 512U, "wide plan default on");
    require(WideVerifyPlan::from_env(Name::standard, admitted, 1024U, "test").rows == 0U, "EXACT wide plan stays off");
    set_env("STRIX_SERVE_WIDE_VERIFY", "0");
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 0U, "explicit wide 0 wins");
    set_env("STRIX_SERVE_WIDE_VERIFY", nullptr);

    // Back to inactive: the defaults return to off without re-reading the cached switches.
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    require(!strix::serve::speculative_replay_enabled(Name::fast), "replay default off again");
    require(!strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "grouped default off again");
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 0U, "wide plan default off again");
}

// The arm of the control: exact "1" and "shape"; anything else is off. Only an active bind keeps the shape guard.
void arms() {
    using strix::serve::FixedRoundArm;
    static_assert(FixedSpecRound::parse_arm(nullptr) == FixedRoundArm::off);
    static_assert(FixedSpecRound::parse_arm("") == FixedRoundArm::off);
    static_assert(FixedSpecRound::parse_arm("0") == FixedRoundArm::off);
    static_assert(FixedSpecRound::parse_arm("1") == FixedRoundArm::composed);
    static_assert(FixedSpecRound::parse_arm("shape") == FixedRoundArm::shape);
    static_assert(FixedSpecRound::parse_arm("10") == FixedRoundArm::off);
    static_assert(FixedSpecRound::parse_arm("Shape") == FixedRoundArm::off);
    std::ostringstream out;
    (void)FixedSpecRound::bind(FixedRoundArm::shape, Name::fast, false, &out);
    require(FixedSpecRound::active() && FixedSpecRound::shape_guard(), "shape arm binds the guard");
    require(contains(out.str(), "strix-fixed-round/v2 state=on reason=none backend=cuda tier=fast depth=7 lane_rows=8 "
                                "implies=wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,"
                                "banded-tensor-head-wide-rows arm=shape control=round-off+implied-explicit\n"),
            "shape receipt names the arm and its control");
    const auto single = FixedSpecRound::bind(FixedRoundArm::shape, Name::fast, false, nullptr, true, 1U);
    require(!single.active && std::string_view(single.reason) == "requires-two-slots", "C1 has no shaped defaults");
    (void)FixedSpecRound::bind(FixedRoundArm::composed, Name::fast, false, nullptr);
    require(FixedSpecRound::active() && !FixedSpecRound::shape_guard(), "composed arm: no guard");
    std::ostringstream exact;
    (void)FixedSpecRound::bind(FixedRoundArm::shape, Name::standard, false, &exact);
    require(!FixedSpecRound::active() && !FixedSpecRound::shape_guard() &&
                contains(exact.str(), "state=off reason=requires-fast-or-turbo") && !contains(exact.str(), "arm=shape"),
            "EXACT: the shape arm stays off");
    (void)FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, true, nullptr);
    require(!FixedSpecRound::shape_guard(), "HIP: the shape arm stays off");
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    require(!FixedSpecRound::shape_guard(), "unset: no guard");
}

using strix::serve::FixedRoundCommit;
using strix::serve::FixedRoundLane;
using strix::serve::FixedRoundLimits;
using strix::serve::FixedRoundShape;

std::vector<FixedRoundLane> full_lanes(unsigned count, unsigned room = FixedSpecRound::depth) {
    std::vector<FixedRoundLane> lanes;
    for (unsigned i = 0; i < count; ++i) lanes.push_back({i, room, true});
    return lanes;
}

bool reason_is(const FixedRoundShape& shape, const char* reason) { return std::string(shape.reason) == reason; }

// Capture: the whole shapes of C2-C64, the padded rung, and each invalid form with its first reason.
void capture() {
    const FixedRoundLimits wide{512U, 512U, 512U, true};
    const auto c8 = FixedSpecRound::capture(full_lanes(8U), {512U, 64U, 64U, true});
    require(c8.valid() && c8.lanes == 8U && c8.padded_lanes == 8U && c8.rows == 64U && c8.depth == 7U &&
                c8.drafted_rows == 56U, "C8 captures 64 rows");
    const auto c64 = FixedSpecRound::capture(full_lanes(64U), wide);
    require(c64.valid() && c64.rows == 512U && c64.drafted_rows == 448U, "C64 captures 512 rows");
    const auto c5 = FixedSpecRound::capture(full_lanes(5U), wide);
    require(c5.valid() && c5.padded_lanes == 8U && c5.rows == 64U, "C5 pads to the 8-lane rung");
    const auto c2 = FixedSpecRound::capture(full_lanes(2U), wide);
    require(c2.valid() && c2.rows == 16U, "C2 is the smallest shape");
    // Lanes near their end draft less; the shape keeps their K + 1 rows and stays whole.
    auto ragged = full_lanes(4U);
    ragged[1].room = 2U;
    ragged[3].room = 0U;
    const auto partial = FixedSpecRound::capture(ragged, wide);
    auto full_depth = wide;
    full_depth.full_depth = true;
    require(reason_is(FixedSpecRound::capture(ragged, full_depth), "partial-depth"),
            "shape declines partial-depth live lanes before padding");
    require(FixedSpecRound::capture(full_lanes(8U), full_depth).rows == 64U &&
            FixedSpecRound::capture(full_lanes(64U), full_depth).rows == 512U,
            "full-depth C8 and C64 still name the fixed graph");
    require(FixedSpecRound::capture(full_lanes(5U), full_depth).valid(),
            "a bucket can still pad unoccupied lanes");
    require(partial.valid() && partial.depth == 7U && partial.drafted_rows == 16U && partial.rows == 32U,
            "ragged rooms keep the shape");

    // The C64 receipts: a 64-row verify budget left no spare (offered 0) while the bucket stayed 512 rows.
    require(reason_is(FixedSpecRound::capture(full_lanes(64U), {512U, 64U, 512U, true}), "verify-budget-below-shape"),
            "C64 with a 64-row budget runs narrow");
    require(reason_is(FixedSpecRound::capture(full_lanes(64U), {512U, 512U, 256U, true}), "physical-rows-below-shape"),
            "C64 above the physical pass runs narrow");
    require(reason_is(FixedSpecRound::capture(full_lanes(64U), {256U, 512U, 512U, true}), "rows-above-plan"),
            "C64 above the admitted plan runs narrow");
    require(reason_is(FixedSpecRound::capture(full_lanes(64U), {512U, 512U, 512U, false}), "resident-drafts-refused"),
            "refused resident drafts run narrow");
    require(reason_is(FixedSpecRound::capture(full_lanes(64U, 0U), wide), "zero-depth"),
            "a round with no draft never pads");
    require(reason_is(FixedSpecRound::capture(full_lanes(1U), wide), "single-lane"), "C1 is not a wide shape");
    require(reason_is(FixedSpecRound::capture(full_lanes(65U), {1024U, 1024U, 1024U, true}), "rows-above-plan"),
            "65 lanes exceed the largest program");
    auto twice = full_lanes(3U);
    twice[2].slot = 0U;
    require(reason_is(FixedSpecRound::capture(twice, wide), "duplicate-slot"), "one slot per lane");
    auto deep = full_lanes(3U);
    deep[1].room = 8U;
    require(reason_is(FixedSpecRound::capture(deep, wide), "room-above-depth"), "room above K is invalid");
    // Cancellation: a lane that is not live keeps its slot out of the shape (and may share it with a live one).
    auto cancelled = full_lanes(3U);
    cancelled[1].live = false;
    cancelled[1].slot = 0U;
    const auto after_cancel = FixedSpecRound::capture(cancelled, wide);
    require(after_cancel.valid() && after_cancel.lanes == 2U && after_cancel.rows == 16U,
            "a cancelled lane leaves the shape");
    cancelled[2].live = false;
    require(reason_is(FixedSpecRound::capture(cancelled, wide), "single-lane"), "one live lane is not a shape");
    // The receipt line.
    const auto line = FixedSpecRound::shape_receipt(FixedSpecRound::capture(full_lanes(64U), {512U, 64U, 512U, true}), 64U);
    require(line == "strix-fixed-round-shape/v1 width=64 lanes=64 padded_lanes=64 rows=512 depth=7 drafted_rows=448 "
                    "status=narrow reason=verify-budget-below-shape", "shape receipt");
}

// Deterministic target: the greedy successor of a token.
constexpr std::uint32_t kVocabulary = 997U;
std::uint32_t target_next(std::uint32_t token) { return (token * 31U + 7U) % kVocabulary; }

// One verify slab per lane: row 0 is the pending input, row r + 1 is draft r; picks[row] is the target after it.
// Lane rows past the room and padded lanes hold sentinel garbage the accept must never read.
struct Slabs {
    std::vector<std::uint32_t> drafts, picks;
};

Slabs build_slabs(const FixedRoundShape& shape, const std::vector<FixedRoundLane>& lanes,
                  const std::vector<std::uint32_t>& pending, const std::vector<std::vector<std::uint32_t>>& proposals) {
    Slabs s{std::vector<std::uint32_t>(shape.rows, 0xdeadU), std::vector<std::uint32_t>(shape.rows, 0xbeefU)};
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (!lanes[i].live) continue;
        const auto base = i * FixedSpecRound::lane_rows;
        std::uint32_t input = pending[i];
        for (unsigned r = 0; r <= lanes[i].room; ++r) {
            s.picks[base + r] = target_next(input);
            if (r < lanes[i].room) {
                s.drafts[base + r] = proposals[i][r];
                input = proposals[i][r];
            }
        }
    }
    return s;
}

// Null, partial and full acceptance in one captured round, with a ragged lane, a cancelled lane and a stop.
void accept_prefixes() {
    std::vector<FixedRoundLane> lanes{{10U, 7U, true}, {11U, 7U, true}, {12U, 7U, true}, {13U, 3U, true},
                                      {14U, 7U, false}};
    const std::vector<std::uint32_t> pending{1U, 2U, 3U, 4U, 5U};
    std::vector<std::vector<std::uint32_t>> proposals(lanes.size());
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        std::uint32_t t = pending[i];
        for (unsigned r = 0; r < lanes[i].room; ++r) proposals[i].push_back(t = target_next(t));
    }
    proposals[0][0] ^= 1U;   // null acceptance: the first draft misses -> keep 1
    proposals[1][3] ^= 1U;   // partial: 3 drafts match -> keep 4
    // lane 2: full (keep 8); lane 3: ragged room 3, full -> keep 4; lane 4: cancelled, commits nothing
    const auto shape = FixedSpecRound::capture(lanes, {512U, 512U, 512U, true});
    require(shape.valid() && shape.lanes == 4U && shape.padded_lanes == 4U, "prefix round captures");
    const auto slabs = build_slabs(shape, lanes, pending, proposals);
    std::vector<FixedRoundCommit> out(lanes.size());
    // `lanes` spans five entries but only four live lanes are padded to four: the accept refuses lanes past the rung.
    require(FixedSpecRound::accept(shape, lanes, slabs.drafts, slabs.picks, out) == 0U,
            "more lane entries than the rung is invalid");
    lanes.pop_back();
    const auto written = FixedSpecRound::accept(shape, lanes, slabs.drafts, slabs.picks, out);
    require(written == 4U, "four live commits");
    require(out[0] == FixedRoundCommit{10U, 1U, target_next(1U)}, "null acceptance keeps the pending row");
    require(out[1].slot == 11U && out[1].keep == 4U && out[1].anchor == slabs.picks[8U + 3U], "partial keeps 4");
    require(out[2].slot == 12U && out[2].keep == 8U && out[2].anchor == slabs.picks[16U + 7U], "full keeps 8");
    require(out[3].slot == 13U && out[3].keep == 4U, "ragged lane keeps its room + 1");
    // A stop pick ends the prefix at its row.
    const std::uint32_t stop = slabs.picks[16U + 2U];
    const std::vector<std::uint32_t> stops{stop};
    std::vector<FixedRoundCommit> stopped(lanes.size());
    (void)FixedSpecRound::accept(shape, lanes, slabs.drafts, slabs.picks, stopped, stops);
    require(stopped[2].keep == 3U && stopped[2].anchor == stop, "a stop pick is emitted and ends the window");
    // An invalid shape commits nothing.
    const auto invalid = FixedSpecRound::capture(lanes, {512U, 8U, 512U, true});
    require(!invalid.valid() && FixedSpecRound::accept(invalid, lanes, slabs.drafts, slabs.picks, out) == 0U,
            "an invalid shape commits nothing");
}

// Many rounds: the captured fixed round and the incumbent narrow round (unpadded windows of room + 1 rows, the same
// greedy_verified_rows rule) commit the same ids, which are plain greedy decode, whatever the drafter proposes; a
// lane is cancelled mid-run and the others keep their slots and streams.
void rounds_match_plain() {
    constexpr unsigned kLanes = 5U, kRounds = 24U, kTokens = kRounds * FixedSpecRound::lane_rows;
    std::vector<FixedRoundLane> lanes;
    std::vector<std::uint32_t> pending, plain_pending;
    std::vector<std::vector<std::uint32_t>> fixed_ids(kLanes), narrow_ids(kLanes), plain(kLanes);
    for (unsigned i = 0; i < kLanes; ++i) {
        lanes.push_back({20U + i, 0U, true});
        pending.push_back(100U + i);
    }
    auto narrow_pending = pending;
    for (unsigned i = 0; i < kLanes; ++i) {
        std::uint32_t t = pending[i];
        for (unsigned k = 0; k < kTokens + 8U; ++k) plain[i].push_back(t = target_next(t));
    }
    std::uint32_t seed = 12345U;
    const auto next_random = [&seed] {
        seed = seed * 1103515245U + 12345U;
        return (seed >> 16U) & 0x7fffU;
    };
    unsigned null_rounds = 0U, full_rounds = 0U;
    for (unsigned round = 0; round < kRounds; ++round) {
        if (round == 9U) lanes[2].live = false;  // cancelled: keeps slot 22, takes no rows from here on
        std::vector<std::vector<std::uint32_t>> proposals(kLanes);
        for (unsigned i = 0; i < kLanes; ++i) {
            lanes[i].room = lanes[i].live ? next_random() % 8U : 0U;
            std::uint32_t t = pending[i];
            const unsigned miss = next_random() % 10U;  // 0..7: that draft is wrong; 8, 9: all right
            for (unsigned r = 0; r < lanes[i].room; ++r) {
                t = target_next(t);
                proposals[i].push_back(r == miss ? (t + 1U) % kVocabulary : t);
            }
            if (lanes[i].live && lanes[i].room != 0U) {
                null_rounds += miss == 0U;
                full_rounds += miss >= lanes[i].room;
            }
        }
        // The round binds its live lanes in order (lane i owns slab rows [i * lane_rows, ...) of the padded rung);
        // a cancelled lane keeps its slot but takes no lane of the round.
        std::vector<FixedRoundLane> round_lanes;
        std::vector<std::uint32_t> round_pending;
        std::vector<std::vector<std::uint32_t>> round_proposals;
        for (unsigned i = 0; i < kLanes; ++i) {
            if (!lanes[i].live) continue;
            round_lanes.push_back(lanes[i]);
            round_pending.push_back(pending[i]);
            round_proposals.push_back(proposals[i]);
        }
        const auto shape = FixedSpecRound::capture(round_lanes, {512U, 512U, 512U, true});
        if (!shape.valid()) continue;  // zero-depth (every room 0): both routes skip this round alike
        const auto slabs = build_slabs(shape, round_lanes, round_pending, round_proposals);
        std::vector<FixedRoundCommit> out(kLanes);
        const auto written = FixedSpecRound::accept(shape, round_lanes, slabs.drafts, slabs.picks, out);
        for (std::size_t c = 0; c < written; ++c) {
            const auto lane = out[c].slot - 20U;
            const auto base = c * FixedSpecRound::lane_rows;  // commits follow the round's live lane order
            for (unsigned r = 0; r < out[c].keep; ++r) fixed_ids[lane].push_back(slabs.picks[base + r]);
            pending[lane] = out[c].anchor;
        }
        // The incumbent narrow round: one unpadded window per live lane.
        for (unsigned i = 0; i < kLanes; ++i) {
            if (!lanes[i].live) continue;
            std::vector<std::uint32_t> picks;
            std::uint32_t input = narrow_pending[i];
            for (unsigned r = 0; r <= lanes[i].room; ++r) {
                picks.push_back(target_next(input));
                if (r < lanes[i].room) input = proposals[i][r];
            }
            const auto keep = strix::spec::greedy_verified_rows(proposals[i], picks, picks.size());
            narrow_ids[i].insert(narrow_ids[i].end(), picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(keep));
            narrow_pending[i] = picks[keep - 1U];
        }
    }
    require(null_rounds != 0U && full_rounds != 0U, "the run covers null and full acceptance");
    for (unsigned i = 0; i < kLanes; ++i) {
        require(fixed_ids[i] == narrow_ids[i], "fixed and narrow rounds commit the same ids");
        require(!fixed_ids[i].empty() && std::equal(fixed_ids[i].begin(), fixed_ids[i].end(), plain[i].begin()),
                "committed ids are plain greedy decode");
    }
    require(fixed_ids[2].size() < fixed_ids[0].size() || fixed_ids[2].size() < fixed_ids[1].size(),
            "the cancelled lane stops committing");
}

// A fixed wide round keeps every lane's full depth against the per-lane acceptance trim (its padded bucket is verified
// whole); narrow rounds of the same process and every inactive state (EXACT, HIP, unset, packed regime) keep the trim.
void full_depth_bypass() {
    using strix::serve::FixedRoundArm;
    constexpr auto fast = FixedSpecRound::resolve(true, Name::fast, false);
    constexpr auto turbo = FixedSpecRound::resolve(true, Name::turbo, false);
    static_assert(FixedSpecRound::keeps_full_depth(fast, true));
    static_assert(FixedSpecRound::keeps_full_depth(turbo, true));
    static_assert(!FixedSpecRound::keeps_full_depth(fast, false), "a narrow round keeps the trim");
    static_assert(!FixedSpecRound::keeps_full_depth(FixedSpecRound::resolve(true, Name::standard, false), true),
                  "EXACT keeps the trim");
    static_assert(!FixedSpecRound::keeps_full_depth(FixedSpecRound::resolve(true, Name::fast, true), true),
                  "HIP keeps the trim");
    static_assert(!FixedSpecRound::keeps_full_depth(FixedSpecRound::resolve(false, Name::fast, false), true),
                  "unset keeps the trim");
    static_assert(!FixedSpecRound::keeps_full_depth(FixedSpecRound::resolve(true, Name::fast, false, false), true),
                  "packed regime keeps the trim");
    // The process-wide overload reads the bound state: both arms ("1" and "shape") bypass on a wide round.
    auto& bound = FixedSpecRound::bound_state();
    const auto saved = bound;
    for (const auto chosen : {FixedRoundArm::composed, FixedRoundArm::shape}) {
        (void)FixedSpecRound::bind(chosen, Name::fast, false, nullptr);
        require(FixedSpecRound::keeps_full_depth(true), "bound arm keeps the full depth on a wide round");
        require(!FixedSpecRound::keeps_full_depth(false), "bound arm keeps the trim on a narrow round");
    }
    (void)FixedSpecRound::bind(FixedRoundArm::composed, Name::standard, false, nullptr);
    require(!FixedSpecRound::keeps_full_depth(true), "EXACT process keeps the trim");
    (void)FixedSpecRound::bind(FixedRoundArm::off, Name::fast, false, nullptr);
    require(!FixedSpecRound::keeps_full_depth(true), "unrequested process keeps the trim");
    bound = saved;
}

// The shape arm's head (t63 FAST C1: the forced all-rows INT8 head dropped the screened BF16 head on narrow passes):
// "wide" keeps the BF16 head (and its screen) at rows <= 16 and the INT8 band on every wide program; "1" is unchanged.
void wide_rows_head() {
    using strix::lowprec::TensorActivationPolicy;
    using strix::lowprec::TensorWeight;
    using strix::serve::ResidentHeadChoice;
    using strix::serve::ResidentHeadPolicy;
    static_assert(std::string_view(FixedSpecRound::head_all_rows_value(Name::fast)) ==
                  strix::profile::kCudaTensorHeadWideRows);
    static_assert(std::string_view(FixedSpecRound::head_all_rows_value(Name::turbo)) == "wide");
    constexpr ResidentHeadPolicy wide{TensorWeight::int8_row, true, true, TensorActivationPolicy::by_rows, false, true};
    constexpr ResidentHeadPolicy all{TensorWeight::int8_row, true, true, TensorActivationPolicy::by_rows, false, false};
    constexpr ResidentHeadPolicy bf16{};
    static_assert(wide.wide_rows_only() && !all.wide_rows_only());
    static_assert(wide.retain_bf16() && !all.retain_bf16(), "the BF16 image stays for the narrow rows");
    static_assert(!wide.packed_screen() && !bf16.packed_screen(), "the screen is the BF16 plane screen, as without INT8");
    for (unsigned rows = 1U; rows <= strix::lowprec::kTensorW8A16MaxRows; ++rows) {
        require(wide.choose(rows) == ResidentHeadChoice::incumbent && wide.choose(rows) == bf16.choose(rows),
                "wide rows: narrow passes run the tier's head");
        require(wide.screen_matches(rows) == bf16.screen_matches(rows), "wide rows: narrow passes keep the screen");
        require(all.choose(rows) == ResidentHeadChoice::w8a16, "all rows: W8A16 below the band (unchanged)");
    }
    for (unsigned rows : {17U, 24U, 32U, 33U, 64U, 128U, 256U, 512U}) {
        require(wide.choose(rows) == ResidentHeadChoice::w8a8 && wide.choose(rows) == all.choose(rows),
                "wide rows: the INT8 band above 16 rows, as all rows");
        require(!wide.screen_matches(rows), "wide rows: no screen on the INT8 rows");
        require(wide.workspace_rows(rows) == rows && !wide.prefers_batched_bf16(rows),
                "wide rows: the INT8 head serves the whole wide program");
    }
    static_assert(wide.supports_wide_round(true) && !wide.supports_wide_round(false));
    static_assert(!wide.same_nonempty_route(16U, 16U), "the two-lane bucket runs narrow (the tier's program)");
    static_assert(wide.same_nonempty_route(24U, 32U) && wide.same_nonempty_route(56U, 64U) &&
                  wide.same_nonempty_route(512U, 512U));
    static_assert(strix::serve::resident_head_identity(TensorWeight::int8_row, TensorActivationPolicy::by_rows, false,
                      false, true) == strix::serve::kResidentInt8WideRowsHeadIdentity);
    static_assert(strix::serve::resident_head_identity(TensorWeight::int8_row, TensorActivationPolicy::by_rows, false,
                      false, false) == strix::serve::kResidentInt8HeadIdentity);
}

// The shape arm defers to a named depth band over every configured lane (t63 TURBO wide C8: the band's mixed cohort
// program already runs every lane at depth 7; the shaped wide verify program cost +3-4 ms per 64-row round).
void named_band() {
    using strix::serve::FixedRoundArm;
    constexpr auto every = std::numeric_limits<std::uint32_t>::max();
    static_assert(FixedSpecRound::named_band_holds_depth(512U, 64U));
    static_assert(!FixedSpecRound::named_band_holds_depth(512U, 65U));
    static_assert(FixedSpecRound::named_band_holds_depth(64U, 8U) && !FixedSpecRound::named_band_holds_depth(64U, 9U));
    static_assert(!FixedSpecRound::named_band_holds_depth(0U, 8U), "no band");
    static_assert(!FixedSpecRound::named_band_holds_depth(every, 8U), "\"1\" keeps the acceptance trim");
    std::ostringstream out;
    const auto deferred = FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, false, &out, true, 64U, 512U);
    require(!deferred.active && !FixedSpecRound::shape_guard() &&
                std::string_view(deferred.reason) == "named-depth-band" &&
                contains(out.str(), "state=off reason=named-depth-band backend=cuda tier=turbo") &&
                contains(out.str(), "implies=none"),
            "TURBO wide preset band: the shape arm defers");
    const auto wider = FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, false, nullptr, true, 128U, 512U);
    require(wider.active && FixedSpecRound::shape_guard(), "a band below the configured lanes keeps the arm");
    const auto no_band = FixedSpecRound::bind(FixedRoundArm::shape, Name::turbo, false, nullptr, true, 64U, 0U);
    require(no_band.active && FixedSpecRound::shape_guard(), "TURBO without the band keeps the arm");
    const auto every_width = FixedSpecRound::bind(FixedRoundArm::shape, Name::fast, false, nullptr, true, 8U, every);
    require(every_width.active, "\"1\" is not a named band");
    const auto composed = FixedSpecRound::bind(FixedRoundArm::composed, Name::turbo, false, nullptr, true, 64U, 512U);
    require(composed.active, "the composed control arm is unchanged");
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
}

// Applicability per engine family (12-07 survey, wave4/merge/k-fixround2-REPORT.md): every serve route reaches the
// shared cohort decode with speculation; the shaped round needs bind() at load and a CUDA wide verify program.
// HIP routes (MiniMax, GLM, DS41, ERNIE, Hy4, Gemma4, Qwen HIP) resolve off by the shared rule; a CUDA route without
// a wide verify program (Qwen CUDA) is switched off by admit_wide_verify(0); Inkling2 CUDA admits 512 rows.
void engine_families() {
    using strix::serve::FixedRoundArm;
    struct Family {
        const char* engine;
        bool hip;
        unsigned wide_verify_rows;
        bool active;
        const char* reason;
    };
    const Family families[] = {
        {"minimax", true, 0U, false, "hip-priced-wide-round-slower"},
        {"glm", true, 0U, false, "hip-priced-wide-round-slower"},
        {"deepseek41", true, 0U, false, "hip-priced-wide-round-slower"},
        {"ernie", true, 0U, false, "hip-priced-wide-round-slower"},
        {"hy4", true, 0U, false, "hip-priced-wide-round-slower"},
        {"gemma4", true, 0U, false, "hip-priced-wide-round-slower"},
        {"qwen-hip", true, 0U, false, "hip-priced-wide-round-slower"},
        {"qwen-cuda", false, 0U, false, "wide-verify-unavailable"},
        {"inkling2-cuda", false, 512U, true, "none"},
        {"inkling2-hip", true, 512U, false, "hip-priced-wide-round-slower"},
    };
    for (const auto& family : families) {
        for (const Name tier : {Name::fast, Name::turbo}) {
            (void)FixedSpecRound::bind(FixedRoundArm::shape, tier, family.hip, nullptr, true, 64U);
            std::ostringstream out;
            FixedSpecRound::admit_wide_verify(family.wide_verify_rows, out);
            const auto& state = FixedSpecRound::bound_state();
            if (state.active != family.active || std::string_view(state.reason) != family.reason) {
                std::fprintf(stderr, "FAIL engine family %s tier %s: active=%d reason=%s\n", family.engine,
                             std::string(strix::profile::name(tier)).c_str(), state.active ? 1 : 0, state.reason);
                ++failures;
            }
        }
    }
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
}

} // namespace

int main() {
    resolution();
    receipts();
    wide_verify_admission();
    implied_defaults();
    regime();
    arms();
    capture();
    accept_prefixes();
    rounds_match_plain();
    full_depth_bypass();
    wide_rows_head();
    named_band();
    engine_families();
    if (failures != 0) {
        std::fprintf(stderr, "fixed_spec_round_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("fixed_spec_round_tests: PASS");
    return 0;
}
