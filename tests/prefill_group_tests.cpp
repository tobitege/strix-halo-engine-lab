// Host-only tests for the shared prefill grouping rule (several short prompts in one device prefill pass).
#include "strix/serve/prefill_group.hpp"
#include "strix/serve/prefill_group_rows.hpp"
#include "strix/serve/resident_attention_weight_policy.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace strix::serve;

namespace {
int failures = 0;
void check(bool value, const char* label) {
    if (!value) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}
constexpr double kInf = std::numeric_limits<double>::infinity();
const PrefillGroupCost kDs41{170.0, 1.69};  // DS41 pair T_dev(P) = 0.17 s + 1.69 ms/token

std::vector<GroupCandidate> burst(const std::vector<std::uint32_t>& rows, std::uint32_t route = 0) {
    std::vector<GroupCandidate> c;
    for (std::size_t i = 0; i < rows.size(); ++i) c.push_back({100U + i, rows[i], 10U + 2U * i, route});
    return c;
}
std::vector<std::uint64_t> ids(std::initializer_list<std::uint64_t> v) { return v; }
void resident_refusals() {
    const PrefillGroupFacts bf16{.emits_first_route = true, .decode_rows = 8U};
    const auto refusal = [&](auto field) {
        auto facts = bf16;
        facts.*field = true;
        return std::string_view(prefill_group_refusal(facts));
    };
    check(prefill_group_refusal(bf16) == nullptr, "Inkling BF16 is eligible");
    check(refusal(&PrefillGroupFacts::lowbit_timing) == "per-chunk-lowbit-arithmetic", "per-chunk arithmetic is refused");
    check(refusal(&PrefillGroupFacts::compact_prompt_weights) == "compact-prompt-weights", "compact prompt weights are refused");
    check(refusal(&PrefillGroupFacts::narrow_expert_image) == "narrow-expert-image", "unqualified narrow experts are refused");
    auto nvfp4 = bf16;
    nvfp4.narrow_expert_image = nvfp4.narrow_expert_rows_invariant = true;
    check(prefill_group_refusal(nvfp4) == nullptr, "row-invariant narrow experts can group");
    nvfp4.iu4 = true;
    check(std::string_view(prefill_group_refusal(nvfp4)) == "integer-prefill-class",
          "the narrow BF16 proof does not admit an active IU4 operand");
    check(refusal(&PrefillGroupFacts::draft_taps) == "draft-taps", "tap refusal is shared");
    // Tensor images count only when a prompt pass reads them.
    check(prompt_group_tensor_rows_invariant({}), "no tensor image: invariant");
    check(!prompt_group_tensor_rows_invariant({.head_bound = true}), "a row-banded head without a proof refuses");
    check(prompt_group_tensor_rows_invariant({.head_bound = true, .head_fixed = true}),
          "a fixed head takes one arithmetic at every height");
    check(prompt_group_tensor_rows_invariant({.head_bound = true, .head_rows_invariant = true}),
          "a proven head is invariant");
    check(!prompt_group_tensor_rows_invariant({.attention_bound = true}),
          "attention images a prompt pass reads need their own proof");
    check(prompt_group_tensor_rows_invariant({.attention_bound = true, .attention_prompt_bf16 = true}),
          "attention images kept off prompt passes (BF16 prompt rows) do not count");
    check(prompt_group_tensor_rows_invariant({.attention_bound = true, .attention_rows_invariant = true}),
          "proven attention images are invariant");
    check(!prompt_group_tensor_rows_invariant({.head_bound = true, .head_fixed = true, .attention_bound = true}),
          "a fixed head does not prove the attention images");
    check(!prompt_group_tensor_rows_invariant({.head_bound = true, .attention_bound = true,
                                               .attention_prompt_bf16 = true}),
          "BF16 prompt attention does not prove a banded head");
    check(prompt_group_tensor_rows_invariant({.head_bound = true, .head_fixed = true, .attention_bound = true,
                                              .attention_prompt_bf16 = true}),
          "the resident step's CUDA binding (fixed head, E4M3 decode attention) groups prompts");
    // The policy predicates the Inkling binding reads: E4M3 CUDA attention keeps BF16 prompt rows; a replacing
    // tensor attention reads its images on prompt passes.
    constexpr ResidentAttentionWeightPolicy e4m3{.tensor_bound = true, .cuda_e4m3 = true};
    constexpr ResidentAttentionWeightPolicy replacing{.tensor_bound = true};
    static_assert(!e4m3.use_tensor(ResidentAppendKind::prefill, 512U) && e4m3.use_tensor(ResidentAppendKind::decode, 1U));
    static_assert(replacing.use_tensor(ResidentAppendKind::prefill, 512U));
    for (auto field : {&PrefillGroupFacts::iu4, &PrefillGroupFacts::w4a4, &PrefillGroupFacts::a4w4}) {
        check(refusal(field) == "integer-prefill-class", "a bound integer image is refused before execution");
        auto pending = bf16;
        pending.*field = pending.request_arithmetic_pending = true;
        check(prefill_group_refusal(pending) == nullptr, "a prior request's image does not affect a fresh candidate");
    }
    const PrefillGroupCapacity capacity{
        .members = 8U, .rejected_class_mask = kResidentGroupRejected, .route_refusal = resident_prefill_group_route_refusal
    };
    auto pending = capacity;
    pending.reason = "nvfp4-expert-bf16-rows";
    pending.passes = 8U;
    pending.burst_rows = 128U;
    pending.fast = true;
    pending.group_requires_request = true;
    const auto implicit = pending.for_schedule(false, true);
    check(implicit.members == 0U && implicit.passes == 1U && implicit.burst_rows == 0U &&
          std::string_view(implicit.reason) == "pending-group-fast-identity",
          "narrow grouping stays pending without an explicit request");
    const auto requested = pending.for_schedule(false, true, true);
    check(requested.members == 8U && requested.burst_rows == 128U && requested.accepts(0U),
          "an explicit request can use the narrow whole-prompt pass");
    const auto integer = resident_prefill_group_route(0U, true, {.identity = 3U, .integer_class = true});
    auto offers = burst({20U, 21U}, integer);
    std::vector<std::uint64_t> selected;
    const auto why = plan_prefill_group(offers, {}, {}, kInf, capacity, selected);
    check(why != nullptr && std::string_view(why) == "integer-prefill-class" && selected == ids({100U}),
          "sliced integer requests go solo with the same refusal as a bound integer image");
    offers[0].route_class = 0U;
    const auto follower = plan_prefill_group(offers, {}, {}, kInf, capacity, selected);
    check(follower != nullptr && std::string_view(follower) == "integer-prefill-class" && selected == ids({100U}),
          "an incompatible sliced follower keeps its separate solo pass");
    check(!capacity.accepts(resident_prefill_group_route(kGroupSoloShape, true, {})), "tight rows stay solo");
    check(capacity.accepts(resident_prefill_group_route(0U, true, {.identity = 1U, .fp8_attention = true})) &&
          !capacity.accepts(resident_prefill_group_route(0U, false, {.identity = 1U, .fp8_attention = true})),
          "the experimental FP8 route still relies on the sliced arithmetic identity");
    const char* generic = nullptr;
    const auto env = [&](const char* name) -> const char* {
        return std::string_view(name) == "STRIX_SERVE_GROUP_TAPS_REFUSE" ? generic : nullptr;
    };
    check(group_taps_refused(true, nullptr, env) && !group_taps_refused(false, nullptr, env),
          "tap defaults follow the binding");
    check(!group_taps_refused(true, "0", env) && group_taps_refused(false, "1", env),
          "an adapter can supply its legacy setting");
    generic = "1";
    check(group_taps_refused(false, "0", env), "the generic switch wins over the bound alias");
    generic = "0";
    check(!group_taps_refused(true, "1", env), "generic off also wins over the bound alias");
    {
        // The explicit tap switch and the bound draft-tap default of a resident.
        std::map<std::string, const char*> vars;
        const auto read = [&](const char* key) { const auto it = vars.find(key); return it == vars.end() ? nullptr : it->second; };
        vars["STRIX_INKLING_GROUP_TAPS_REFUSE"] = "1";
        vars["STRIX_SERVE_GROUP_TAPS_REFUSE"] = "0";
        check(group_taps_switch(read) == 0, "the explicit tap switch reads the shared name first");
        vars.clear();
        check(group_taps_switch(read) == -1, "an unset tap switch leaves the bound default");
        check(!group_taps_default_refused(-1, true, false), "bound BF16 / NVFP4 expert groups admit draft taps (fixtures)");
        check(group_taps_default_refused(-1, true, true), "the sliced group keeps refusing draft taps (no fixture)");
        check(group_taps_default_refused(-1, false, false), "an unbound resident keeps refusing draft taps");
        check(group_taps_default_refused(1, true, false) && !group_taps_default_refused(0, true, true),
              "the explicit switch wins either way");
    }
    constexpr auto burst_capacity = PrefillGroupCapacity{.members = 4U, .rows = 512U}.with_opt_in_burst(384U);
    static_assert(burst_capacity.for_schedule(true, true, false).burst_rows == 0U);
    static_assert(burst_capacity.for_schedule(true, true, true, 256U).burst_rows == 256U);
    static_assert(burst_capacity.burst_refusal(true, false, 256U) == nullptr);
    static_assert(burst_capacity.burst_refusal(true, true, 256U) == nullptr);
    static_assert(std::string_view(burst_capacity.burst_refusal(false, true, 256U)) == "burst-admission-off");
    static_assert(std::string_view(burst_capacity.burst_refusal(true, true, 1U)) == "burst-row-budget");
}

void qwen_cuda_group_rules() {
    const PrefillGroupPolicy baseline;
    check(baseline.sized_to_pass_if_requested(1024U).short_rows == 64U, "dense CUDA keeps its default short cutoff");
    auto requested = baseline;
    requested.explicit_mode = true;
    const auto dense = requested.sized_to_pass_if_requested(1024U);
    check(dense.short_rows == 513U && dense.max_rows == 1024U, "dense CUDA offers two 512-row members with a 1024-row pass");
    check(requested.sized_to_pass_if_requested(256U).short_rows == 129U, "dense CUDA sizes to the actual packed width");
    const auto dense_off = baseline.sized_to_pass_if_requested(1024U);
    check(dense_off.describe() == baseline.describe(), "dense CUDA unset keeps the serialized policy");
    check(plan_prefill_group(burst({80U, 80U}), dense_off, {}, kInf) == ids({100}) &&
          plan_prefill_group(burst({80U, 80U}), dense, {}, kInf) == ids({100, 101}),
          "dense CUDA held-back grouped geometry requires the explicit arm");
    const auto off = PrefillGroupPolicy::from_env([](const char* key) {
        return std::string(key == std::string_view("STRIX_SERVE_PREFILL_GROUP") ? "0" : "");
    }).sized_to_pass_if_requested(1024U);
    check(off.mode == PrefillGroupPolicy::Mode::off && off.max_rows == baseline.max_rows &&
          off.short_rows == baseline.short_rows &&
          plan_prefill_group(burst({32U, 32U}), off, {}, kInf) == ids({100}),
          "explicit group off preserves the row limits and singleton geometry");
    const auto tall = padded_prefill_group_capacity(8U, 1024U, 16U, 8U, 512U, {}, {});
    const auto offers = burst({512U, 512U});
    auto moe = dense;
    moe.explicit_rows = true;
    moe.max_rows = 512U;
    check(plan_prefill_group(offers, moe, {}, kInf, tall).size() == 1U &&
          plan_prefill_group(offers, dense, {}, kInf, tall).size() == 2U,
          "MoE CUDA 512 versus 1024 admits a tall pair only when both chunks fit");
    for (auto reason : {"tall-group-hc-mma-unqualified", "tall-group-qsa-mma-unqualified",
                        "tall-group-moe-mma-unqualified", "tall-group-ple-a8-unqualified", "row-dependent-lowbit-prefill"}) {
        const PrefillGroupRestriction restriction[] = {{true, reason}};
        const auto refused = padded_prefill_group_capacity(8U, 1024U, 16U, 8U, 512U, {}, restriction);
        const auto tiny = padded_prefill_group_capacity(8U, 1024U, 16U, 8U, 8U, {}, restriction);
        check(refused.rows == 0U && std::string_view(refused.reason) == reason &&
              plan_prefill_group(offers, dense, {}, kInf, refused).size() == 1U, "unqualified tall form refuses with its reason");
        check(tiny.rows == 16U && plan_prefill_group(burst({8U, 8U}), dense, {}, kInf, tiny).size() == 2U,
              "fixed padded groups keep the same form as solo");
    }
    const PrefillGroupRestriction no_decode[] = {{true, "no-resident-decode-state"}};
    const auto refused = padded_prefill_group_capacity(8U, 1024U, 16U, 8U, 8U, no_decode, {});
    check(!refused.accepts(0U) && std::string_view(refused.reason) == "no-resident-decode-state",
          "a global refusal also applies to fixed padded groups");
}

// One-pass burst: the C64 shape, 64 waiting ~50-row prompts on a resident executor that certifies 64
// members x 8,192 rows in one physical pass, as the Inkling policy sizes it (short below chunk + 1, 8 sub-passes).
void one_pass_burst() {
    const auto env = [](const char*) { return std::string(); };
    const auto policy = PrefillGroupPolicy::from_env(env, PrefillGroupPolicy::Mode::automatic, 8193U)
                            .sized_to_pass(8192U, 8U);
    PrefillGroupCapacity cap;
    cap.members = 64U;
    cap.passes = 8U;
    cap.rows = 8U * 8192U;
    cap.member_rows = 8192U;
    cap.max_rows_per_pass = 8192U;
    cap.max_members_per_pass = 64U;
    check(cap.decoding_group_rows(128U, 8192U) == 8192U, "decoding group uses the admitted multi-pass row budget");
    check(cap.decoding_group_rows(128U, 0U) == 0U, "disabled decoding group has no rows");
    check(cap.decoding_group_rows(128U, 65536U) == cap.rows, "decoding group fits the physical capacity");
    check(cap.single_pass().decoding_group_rows(128U, 8192U) == 128U, "one pass still shares a slice with decode");
    const auto wide = policy.widened_for_burst(cap);
    check(policy.max_members == 8U && wide.max_members == 64U && wide.max_rows == 8192U && wide.short_rows == 8193U,
          "burst widens members to the certified pass and rows to ONE physical pass");
    std::vector<std::uint32_t> rows(64U, 50U);
    std::vector<std::uint64_t> got;
    check(plan_prefill_group(burst(rows), policy, {}, kInf, cap, got) == nullptr && got.size() == 8U,
          "the decode-side policy groups 8 of 64");
    check(plan_prefill_group(burst(rows), wide, {}, kInf, cap, got) == nullptr && got.size() == 64U,
          "the burst policy groups all 64");
    check(plan_prefill_group_rows(std::vector<unsigned>(64U, 50U), 8192U).size() == 1U, "64 x 50 rows = one pass");
    // Medium prompts: rows bind before members; a prompt that overflows is skipped (bounded lookahead), not a stop.
    std::vector<std::uint32_t> mixed(40U, 100U);
    mixed[10] = 3000U;
    check(plan_prefill_group(burst(mixed), wide, {}, kInf, cap, got, 4U) == nullptr && got.size() == 40U,
          "40 medium prompts (one 3,000-row) fit one 8,192-row pass");
    std::vector<std::uint32_t> heavy(12U, 700U);
    heavy[2] = 7000U;
    check(plan_prefill_group(burst(heavy), wide, {}, kInf, cap, got, 4U) == nullptr && got.size() == 11U &&
              got[2] == 103U,
          "the overflowing member is skipped and the rest packs the pass");
    std::uint64_t packed = 0U;
    for (const auto id : got) packed += heavy[id - 100U];
    check(packed <= 8192U, "a burst never exceeds one physical pass");
    // Explicit limits bind; an executor without one-pass limits keeps the policy.
    const std::map<std::string, std::string> e{{"STRIX_SERVE_PREFILL_GROUP_MEMBERS", "4"},
                                               {"STRIX_SERVE_PREFILL_GROUP_ROWS", "300"}};
    const auto explicit_env = [&e](const char* name) {
        const auto it = e.find(name);
        return it == e.end() ? std::string() : it->second;
    };
    const auto pinned = PrefillGroupPolicy::from_env(explicit_env).widened_for_burst(cap);
    check(pinned.max_members == 4U && pinned.max_rows == 300U, "explicit members and rows survive the burst");
    PrefillGroupCapacity legacy = cap;
    legacy.max_rows_per_pass = 0U;
    const auto kept = policy.widened_for_burst(legacy);
    check(kept.max_members == policy.max_members && kept.max_rows == policy.max_rows, "no one-pass limits: unchanged");
    PrefillGroupPolicy off = policy;
    off.mode = PrefillGroupPolicy::Mode::off;
    check(!off.widened_for_burst(cap).groups(), "off stays off");
    cap.max_members_per_pass = 128U;
    check(policy.widened_for_burst(cap).max_members == PrefillGroupPolicy::kBurstMaxMembers, "members capped at 64");
    // Class mix: a differently routed prompt (e.g. a <= 16-row solo shape) no longer ends the burst's group.
    cap.max_members_per_pass = 64U;
    auto classes = burst(std::vector<std::uint32_t>(10U, 50U));
    classes[1].route_class = 1U;
    check(wide.route_lookahead == PrefillGroupPolicy::kBurstRouteLookahead && policy.route_lookahead == 0U,
          "the burst bypasses differently routed prompts; the decode-side policy does not");
    plan_prefill_group(classes, policy, {}, kInf, cap, got);
    check(got.size() == 1U, "decode-side: the first other class ends the group");
    plan_prefill_group(classes, wide, {}, kInf, cap, got, 4U);
    check(got.size() == 9U && std::find(got.begin(), got.end(), 101U) == got.end(),
          "burst: the other class is bypassed (it runs in its own pass) and the rest still group");
    for (std::size_t i = 2; i < 7; ++i) classes[i].route_class = 1U;
    plan_prefill_group(classes, wide, {}, kInf, cap, got, 4U);
    check(got.size() == 1U, "more than kBurstRouteLookahead other-class prompts in a row: the group stops (bounded)");
}

// A grouped prompt call whose member failed names the member and its own error (the member's exception is otherwise
// lost in its retired result); the incumbent text stays the prefix.
void group_member_failure_text() {
    const std::string prefix = "cohort lane group: a member's prompt failed";
    check(group_member_failure_message({}, 8U) == prefix, "no failed member: the incumbent text alone");
    const std::array<GroupMemberFailure, 2> two{{
        {3U, true, false, false, "execution_failure", "MTP window owner refused the block"},
        {5U, true, false, false, "execution_failure", "other"}}};
    const auto m = group_member_failure_message(two, 8U);
    check(m.rfind(prefix, 0) == 0, "the incumbent text is the prefix");
    check(m == prefix + " (2 of 8; lane 3: retired no-runtime no-pending-row finish=execution_failure "
                        "error=MTP window owner refused the block)", "first failed member: lane, state, finish and error");
    check(m.find("other") == std::string::npos, "only the first failed member's error is quoted");
    const std::array<GroupMemberFailure, 1> quiet{{{0U, false, false, true, {}, {}}}};
    check(group_member_failure_message(quiet, 2U) == prefix + " (1 of 2; lane 0: no-runtime error=none-recorded)",
          "a member without a runtime and without a recorded error is still named");
}

}  // namespace

int main() {
    group_member_failure_text();
    resident_refusals();
    one_pass_burst();
    qwen_cuda_group_rules();
    {
        const std::vector<unsigned> lengths(8U, 4096U);
        const auto passes = plan_prefill_group_rows(lengths, 6144U, 64U);
        check(passes.size() == 6U, "large prompts fill the pass budget");
        std::size_t slices = 0U;
        std::array<unsigned, 8> committed{};
        for (const auto& pass : passes) {
            unsigned physical_rows = 0U;
            for (const auto& slice : pass) {
                check(slice.offset == committed[slice.member] && slice.offset % 64U == 0U,
                      "long-prompt cuts start on a query tile");
                committed[slice.member] += slice.rows;
                physical_rows += slice.rows;
                ++slices;
            }
            check(physical_rows == (&pass == &passes.back() ? 2048U : 6144U), "shared passes use real rows");
        }
        check(slices == 11U && std::ranges::equal(committed, lengths), "only prompts crossing a budget are sliced");
        const auto solo = plan_prefill_group_rows(lengths, 4096U, 64U);
        check(solo.size() == lengths.size(), "one full chunk per pass when it fills the budget");
        for (const auto& pass : solo)
            check(pass.size() == 1U && pass.front().rows == 4096U, "full-table prompts keep their standalone geometry");
    }
    {
        constexpr std::array lengths{7U, 1U, 10U, 3U, 5U};
        constexpr unsigned kBudget = 7U;
        std::array<unsigned, lengths.size()> committed{};
        const auto passes = plan_prefill_group_rows(lengths, kBudget);
        check(passes.size() == 4U, "ragged members fill all but the last pass");
        for (const auto& pass : passes) {
            unsigned physical_rows = 0U;
            std::size_t next_member = 0U;
            for (const auto& slice : pass) {
                check(slice.member >= next_member && slice.offset == committed[slice.member] && slice.rows > 0U &&
                          slice.rows <= lengths[slice.member] - slice.offset, "ragged pass appends one contiguous slice per lane");
                next_member = slice.member + 1U;
                committed[slice.member] += slice.rows;
                physical_rows += slice.rows;
            }
            check(physical_rows == kBudget || &pass == &passes.back(), "spare rows fill the current pass");
            check(physical_rows <= kBudget, "physical row budget");
        }
        check(committed == lengths, "all ragged prompt rows execute once");
        bool invalid = false;
        try { (void)plan_prefill_group_rows(lengths, 4U, 5U); } catch (const std::invalid_argument&) { invalid = true; }
        check(invalid, "the alignment must fit the budget");
    }
    {
        constexpr std::array lengths{63U, 129U, 65U};
        const auto passes = plan_prefill_group_rows(lengths, 128U, 64U);
        check(passes.size() == 3U, "an unaligned remainder can leave unused budget");
        if (passes.size() == 3U) {
            check(passes[0].size() == 2U && passes[0].back().rows == 64U, "a cut uses only whole tiles");
            check(passes[1].size() == 1U && passes[1].front().offset == 64U && passes[1].front().rows == 65U,
                  "a final tail keeps its exact length");
            check(passes[2].size() == 1U && passes[2].front().member == 2U, "a blocked member runs in the next pass");
        }
    }
    const PrefillGroupPolicy def;
    // The C8 burst of the DS41 receipt: eight prompts of 17-46 tokens, 191 rows, nothing decoding yet.
    const auto c8 = burst({20, 17, 23, 21, 46, 22, 19, 23});
    check(plan_prefill_group(c8, def, kDs41, kInf) == ids({100, 101, 102, 103, 104, 105, 106, 107}),
          "eight short prompts of different lengths form one group");
    // A single request: unchanged path (itself, alone).
    check(plan_prefill_group(burst({20}), def, kDs41, kInf) == ids({100}), "a single request runs alone");
    check(plan_prefill_group(std::vector<GroupCandidate>{}, def, kDs41, kInf).empty(), "no candidate: no pass");
    // The oldest prompt is always in, even when it alone exceeds the budget; it never waits for company.
    check(plan_prefill_group(c8, def, kDs41, 10.0) == ids({100}), "a tight gap budget leaves the oldest alone");
    // Gap budget: 170 + 1.69 x rows <= budget. 20+17 = 37 rows -> 232.5 ms; +23 = 60 -> 271.4 ms.
    check(plan_prefill_group(c8, def, kDs41, 240.0) == ids({100, 101}), "budget bounds the company");
    check(plan_prefill_group(c8, def, kDs41, std::numeric_limits<double>::quiet_NaN()) == ids({100}), "NaN budget: no company");
    {   // DAYAUDIT 3: the group transport has no embedding rows: an image prompt runs alone and ends the company
        auto img = burst({20, 17, 23, 21});
        img[2].image_rows = true;
        check(plan_prefill_group(img, def, kDs41, kInf) == ids({100, 101}), "an image candidate ends the company");
        img[0].image_rows = true;
        check(plan_prefill_group(img, def, kDs41, kInf) == ids({100}), "an image head runs alone");
        check(std::string(kGroupImageDecline) == "image rows not supported in groups", "image decline reason");
    }
    {   // DAYAUDIT 4: asymmetric ranks. Rank 0 holds groups of 8; rank 1 has the group off, or 2 members: rank 0 must
        // plan with the pair's minimum, never a group of 8 that rank 1 cannot hold.
        PrefillGroupCapacity cap0;
        cap0.members = 8; cap0.rows = 512; cap0.member_rows = 63; cap0.windows = 64; cap0.local_rows = 512; cap0.window_rows = 8;
        cap0.split_class_mask = 1U; cap0.rejected_class_mask = 4U;
        check(plan_prefill_group(c8, def, kDs41, kInf, cap0).size() == 8U, "rank 0 alone: a group of eight");
        PrefillGroupPolicy off = def; off.mode = PrefillGroupPolicy::Mode::off;
        PrefillGroupCapacity none = cap0; none.members = 0;
        const auto with_off = agree_prefill_group(def, cap0, prefill_group_words(off, none));
        check(!with_off.policy.groups() && with_off.capacity.members == 0U && std::string(with_off.capacity.reason) == "peer-capacity",
              "peer group off: no group");
        check(plan_prefill_group(c8, with_off.policy, kDs41, kInf, with_off.capacity) == ids({100}), "peer group off: rank 0 runs alone");
        PrefillGroupPolicy two = def; two.max_members = 2;
        PrefillGroupCapacity cap1 = cap0; cap1.members = 2; cap1.rows = 128;
        const auto with_two = agree_prefill_group(def, cap0, prefill_group_words(two, cap1));
        check(with_two.policy.max_members == 2U && with_two.capacity.members == 2U && with_two.capacity.rows == 128U &&
                  std::string(with_two.capacity.reason) == "pair-minimum", "peer of two members: the minimum");
        check(plan_prefill_group(c8, with_two.policy, kDs41, kInf, with_two.capacity) == ids({100, 101}), "peer of two: groups of two");
        // the agreement is symmetric in its result
        const auto from1 = agree_prefill_group(two, cap1, prefill_group_words(def, cap0));
        check(prefill_group_words(from1.policy, from1.capacity) == prefill_group_words(with_two.policy, with_two.capacity),
              "both ranks reach the same limits");
        PrefillGroupCapacity w16 = cap0; w16.window_rows = 16;
        check(agree_prefill_group(def, cap0, prefill_group_words(def, w16)).capacity.members == 0U, "window rows differ: no group");
        const auto equal = agree_prefill_group(def, cap0, prefill_group_words(def, cap0));
        check(prefill_group_words(equal.policy, equal.capacity) == prefill_group_words(def, cap0),
              "equal ranks: unchanged");
        check(plan_prefill_group(c8, equal.policy, kDs41, kInf, equal.capacity) == ids({100, 101, 102, 103, 104, 105, 106, 107}),
              "equal ranks: all eight candidates still group");
    }
    // Members cap and rows cap.
    PrefillGroupPolicy p3 = def; p3.max_members = 3;
    check(plan_prefill_group(c8, p3, kDs41, kInf) == ids({100, 101, 102}), "members cap");
    PrefillGroupPolicy r60 = def; r60.max_rows = 60;
    check(plan_prefill_group(c8, r60, kDs41, kInf) == ids({100, 101, 102}), "rows cap 60 = 20+17+23");
    PrefillGroupPolicy r59 = def; r59.max_rows = 59;
    check(plan_prefill_group(c8, r59, kDs41, kInf) == ids({100, 101}), "rows cap 59 stops before 23");
    // Only short prompts group: a long first prompt runs alone; a long later one ends the group (arrival order kept).
    check(plan_prefill_group(burst({64, 20, 17}), def, kDs41, kInf) == ids({100}), "a 64-row first prompt runs alone");
    check(plan_prefill_group(burst({20, 17, 300, 21}), def, kDs41, kInf) == ids({100, 101}), "a long prompt ends the group");
    check(plan_prefill_group(burst({63, 1}), def, kDs41, kInf) == ids({100, 101}), "63 rows is short");
    // R1: a different route class ends the group (never re-selected from the group's total).
    auto mixed = burst({20, 17, 23});
    mixed[2].route_class = 1;
    check(plan_prefill_group(mixed, def, kDs41, kInf) == ids({100, 101}), "route class differs: not in the group");
    mixed[0].route_class = 1; mixed[1].route_class = 1;
    check(plan_prefill_group(mixed, def, kDs41, kInf) == ids({100, 101, 102}), "same non-default class groups");
    {
        auto alternating = burst({20, 17, 21, 23, 11});
        alternating[1].route_class = 1;
        alternating[3].route_class = 1;
        auto look = def;
        look.route_lookahead = 1;
        check(plan_prefill_group(alternating, def, kDs41, kInf) == ids({100}), "default keeps the route barrier");
        check(plan_prefill_group(alternating, look, kDs41, kInf) == ids({100, 102}), "lookahead joins one routed follower");
        look.route_lookahead = 2;
        check(plan_prefill_group(alternating, look, kDs41, kInf) == ids({100, 102, 104}), "lookahead preserves route and order");
        check(plan_prefill_group(alternating, look, kDs41, kDs41.ms(40)) == ids({100}), "lookahead respects wall budget");
        alternating[3].overtakes = kMaxQueueOvertakes;
        check(plan_prefill_group(alternating, look, kDs41, kInf) == ids({100, 102}), "lookahead respects the fairness barrier");
        alternating[1].image_rows = true;
        check(plan_prefill_group(alternating, look, kDs41, kInf) == ids({100}), "lookahead respects the image barrier");
    }
    // A failed / cancelled request is not offered again: the rest still group in arrival order.
    auto without = burst({20, 17, 23, 21});
    without.erase(without.begin() + 1);
    check(plan_prefill_group(without, def, kDs41, kInf) == ids({100, 102, 103}), "a removed member leaves the rest grouped");
    // Zero-row candidates never group.
    check(plan_prefill_group(burst({20, 0, 17}), def, kDs41, kInf) == ids({100}), "zero rows end the group");
    // Off: every prompt alone (the previous path).
    PrefillGroupPolicy off = def; off.mode = PrefillGroupPolicy::Mode::off;
    check(plan_prefill_group(c8, off, kDs41, kInf) == ids({100}), "off: oldest alone");
    // Limits sized to the owner's pass (sized_to_pass): the meas15 C8 burst of eight ~347-row prompts. With the short
    // defaults (64 / 512) every prompt runs alone; with a 1,024-row pass two equal prompts share each pass, a third does not fit.
    {
        const auto mid8 = burst({347, 347, 347, 347, 347, 347, 347, 347});
        PrefillGroupCapacity cap;
        cap.rows = 1024U;
        check(plan_prefill_group(mid8, def, kDs41, kInf, cap) == ids({100}), "short defaults: a 347-row prompt runs alone");
        const auto sized = def.sized_to_pass(1024U);
        check(sized.max_rows == 1024U && sized.short_rows == 513U && sized.storage_rows(8192U) == 512U,
              "sized to a 1024-row pass: rows 1024, members up to 512 rows");
        cap.member_rows = sized.storage_rows(8192U);
        check(plan_prefill_group(mid8, sized, kDs41, kInf, cap) == ids({100, 101}), "two 347-row prompts share one pass");
        check(plan_prefill_group(burst({512, 512, 1}), sized, kDs41, kInf, cap) == ids({100, 101}), "two half-pass members fill it");
        check(plan_prefill_group(burst({513, 20}), sized, kDs41, kInf, cap) == ids({100}), "over half a pass runs alone");
        check(plan_prefill_group(c8, sized, kDs41, kInf, cap) == plan_prefill_group(c8, def, kDs41, kInf, cap),
              "short bursts group as before");
        check(def.sized_to_pass(1U).short_rows == def.short_rows && def.sized_to_pass(64U).short_rows == def.short_rows &&
              def.sized_to_pass(64U).max_rows == def.max_rows, "a pass below the defaults never lowers them");
        PrefillGroupPolicy fam = def; fam.short_rows = 1025U; fam.explicit_rows = true; fam.max_rows = 300U;
        const auto kept = fam.sized_to_pass(1024U);
        check(kept.short_rows == 1025U && kept.max_rows == 300U, "a larger family limit and explicit rows are kept");
        PrefillGroupPolicy offp = def; offp.mode = PrefillGroupPolicy::Mode::off;
        check(!offp.sized_to_pass(1024U).groups() && offp.sized_to_pass(1024U).storage_rows(8192U) == 0U, "off stays off");
    }
    // Order is enforced.
    bool threw = false;
    try { auto bad = burst({20, 17}); bad[1].arrival_seq = 1; (void)plan_prefill_group(bad, def, kDs41, kInf); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "candidates out of arrival order are refused");

    // Environment switch.
    std::map<std::string, std::string> e;
    auto env = [&](const char* k) { const auto it = e.find(k); return it == e.end() ? std::string{} : it->second; };
    check(PrefillGroupPolicy::from_env(env).mode == PrefillGroupPolicy::Mode::automatic, "unset: default auto");
    check(PrefillGroupPolicy::from_env(env, PrefillGroupPolicy::Mode::off).mode == PrefillGroupPolicy::Mode::off,
          "unset: family default off is kept");
    check(PrefillGroupPolicy::from_env(env, PrefillGroupPolicy::Mode::off, 48).short_rows == 48, "family short limit");
    e["STRIX_SERVE_PREFILL_GROUP"] = "auto";
    check(PrefillGroupPolicy::from_env(env, PrefillGroupPolicy::Mode::off).groups(), "auto overrides family off");
    e["STRIX_SERVE_PREFILL_GROUP"] = "0";
    check(!PrefillGroupPolicy::from_env(env).groups(), "0 = off");
    e["STRIX_SERVE_PREFILL_GROUP"] = "auto";
    e["STRIX_SERVE_PREFILL_GROUP_MEMBERS"] = "4";
    e["STRIX_SERVE_PREFILL_GROUP_ROWS"] = "128";
    const auto p = PrefillGroupPolicy::from_env(env);
    check(p.max_members == 4 && p.max_rows == 128, "members and rows from the environment");
    check(p.explicit_rows && p.sized_to_pass(1024U).max_rows == 128U, "explicit rows survive sized_to_pass");
    e["STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS"] = "65";
    const auto short_limit = PrefillGroupPolicy::from_env(env).sized_to_pass(4096U, 8U);
    check(short_limit.short_rows == 65U && short_limit.max_rows == 128U && short_limit.requested_grouping(),
          "explicit short and total rows survive multipass sizing");
    for (const char* bad : {"0", "-1", "25rows", "1073741825"}) {
        e["STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS"] = bad;
        threw = false;
        try { (void)PrefillGroupPolicy::from_env(env); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid short-row override refused");
    }
    e.erase("STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS");
    for (const char* bad : {"maybe", "2"}) {
        e["STRIX_SERVE_PREFILL_GROUP"] = bad;
        threw = false;
        try { (void)PrefillGroupPolicy::from_env(env); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid switch value refused");
    }
    e["STRIX_SERVE_PREFILL_GROUP"] = "auto";
    e["STRIX_SERVE_PREFILL_GROUP_MEMBERS"] = "1";
    threw = false;
    try { (void)PrefillGroupPolicy::from_env(env); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "one member is refused");

    if (failures != 0) { std::cerr << failures << " prefill group test(s) failed\n"; return 1; }
    std::cout << "prefill group tests passed\n";
    return 0;
}
