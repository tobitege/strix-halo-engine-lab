// Host tests of the served cohort draft-round lever (include/strix/spec/mtp/cohort_round_draft_batch.hpp): the
// declaration (bitwise, default ON), the switch values, and when a served round asks for the multi-session batch.
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"
#include "strix/spec/resident_runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

#if defined(_MSC_VER)
#include <crtdbg.h>
#endif

using namespace strix;

namespace {
int failures = 0;
void check(bool value, const char* label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

void declaration() {
    const auto& row = spec::cohort_round_draft_batch_lever;
    check(row.exactness == lever::Exactness::bitwise, "the lever keeps every bit");
    check(row.default_on, "default on (measured C4/C8 gain, bitwise)");
    check(row.regime.axis == lever::Axis::none, "no regime input");
    check(std::string_view(row.env) == "STRIX_COHORT_DRAFT_BATCH", "switch name");
    check(std::string_view(row.env) != "STRIX_MTP_DRAFT_BATCH", "distinct from the every-route batch switch");
}

void switch_values() {
    const auto automatic = spec::cohort_round_draft_batch_choice(nullptr);
    check(automatic.on && automatic.origin == lever::Origin::builtin, "unset: on (built-in default)");
    check(spec::cohort_round_draft_batch_choice("").on, "empty: on");
    const auto off = spec::cohort_round_draft_batch_choice("0");
    check(!off.on && off.origin == lever::Origin::explicit_switch, "0: off (explicit)");
    const auto on = spec::cohort_round_draft_batch_choice("1");
    check(on.on && on.origin == lever::Origin::explicit_switch, "1: on (explicit)");
    bool threw = false;
    try {
        static_cast<void>(spec::cohort_round_draft_batch_choice("yes"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "any other value is refused");
}

void round_preference() {
    static_assert(!spec::cohort_round_prefers_draft_batch(true, true, 0U));
    static_assert(!spec::cohort_round_prefers_draft_batch(true, false, 1U));
    static_assert(spec::cohort_round_prefers_draft_batch(true, false, 2U));
    static_assert(spec::cohort_round_prefers_draft_batch(true, false, 4U));
    static_assert(spec::cohort_round_prefers_draft_batch(false, true, 4U));
    static_assert(!spec::cohort_round_prefers_draft_batch(false, false, 4U));
    static_assert(!spec::cohort_split_draft_batches(false, false, true, 16U, 8U));
    static_assert(!spec::cohort_split_draft_batches(false, true, true, 8U, 8U));
    static_assert(!spec::cohort_split_draft_batches(true, true, false, 16U, 8U));
    static_assert(spec::cohort_split_draft_batches(false, true, true, 9U, 8U));
    static_assert(spec::cohort_split_draft_batches(false, true, true, 16U, 8U));
    static_assert(spec::cohort_split_draft_batches(true, false, true, 16U, 8U));
    check(!spec::cohort_round_prefers_draft_batch(true, true, 1U), "a lone lane never asks for the batch");
    check(spec::cohort_round_prefers_draft_batch(true, false, 3U), "three lanes ask with the lever on");
    check(!spec::cohort_round_prefers_draft_batch(false, false, 3U), "lever off and no full round: per-lane chains");
    // The private route's cohort cycles ask under the lever alone: the same answer as a served round without the
    // full-round request, for every session count.
    static_assert(!spec::cohort_cycle_prefers_draft_batch(true, 1U));
    static_assert(spec::cohort_cycle_prefers_draft_batch(true, 2U));
    static_assert(!spec::cohort_cycle_prefers_draft_batch(false, 8U));
    for (std::size_t n = 0; n <= 16U; ++n)
        for (const bool lever : {false, true})
            check(spec::cohort_cycle_prefers_draft_batch(lever, n) == spec::cohort_round_prefers_draft_batch(lever, false, n),
                  "private cycle = served round without a full-round request");
    check(spec::cohort_cycle_prefers_draft_batch(spec::cohort_round_draft_batch_choice(nullptr).on, 4U),
          "default: a four-session private cycle asks for the batch");
    check(!spec::cohort_cycle_prefers_draft_batch(spec::cohort_round_draft_batch_choice("0").on, 4U),
          "STRIX_COHORT_DRAFT_BATCH=0 restores per-session chains on the private route");
}

void split_passes() {
    std::array<unsigned, 16> lanes{};
    for (unsigned i = 0; i < lanes.size(); ++i) lanes[i] = i;
    for (const auto width : {9U, 16U}) {
        std::array<std::size_t, 2> sizes{};
        std::size_t visited = 0;
        std::size_t passes = 0;
        spec::for_each_resident_draft_pass(std::span<const unsigned>(lanes).first(width), 8U,
            spec::DraftPassPacking::balanced, [&](auto part, std::size_t first) {
                if (passes < sizes.size()) sizes[passes] = part.size();
                ++passes;
                check(first == visited, "no gap between draft passes");
                for (auto lane : part) check(lane == visited++, "draft pass keeps original lane order");
            });
        check(passes == 2U && visited == width &&
              sizes == (width == 9U ? std::array<std::size_t, 2>{5U, 4U} : std::array<std::size_t, 2>{8U, 8U}),
              "nine and sixteen lanes fit in two multi-lane batches");
    }
}

// AT-085: the incumbent-regime served round (no full-round request) splits by default above the head's 8 rows, so
// 16 / 64 drafting lanes run 2 / 8 batches instead of 16 / 64 single-lane chains; at most 8 never splits.
void split_default() {
    const bool split = spec::mtp_draft_batch_split();
    check(split, "STRIX_MTP_DRAFT_BATCH_SPLIT defaults on");
    check(!spec::cohort_split_draft_batches(false, split, true, 8U, 8U), "eight lanes stay one batch");
    check(!spec::cohort_split_draft_batches(false, split, false, 64U, 8U), "batch off: per-lane chains (override kept)");
    std::array<unsigned, 64> lanes{};
    for (unsigned i = 0; i < lanes.size(); ++i) lanes[i] = i;
    for (const auto width : {9U, 16U, 24U, 64U}) {
        check(spec::cohort_split_draft_batches(false, split, true, width, 8U), "incumbent round above 8 splits");
        std::size_t passes = 0, visited = 0, widest = 0;
        spec::for_each_resident_draft_pass(std::span<const unsigned>(lanes).first(width), 8U,
            spec::DraftPassPacking::balanced, [&](auto part, std::size_t first) {
                ++passes;
                widest = std::max(widest, part.size());
                check(first == visited && part.size() >= 2U, "every pass is a multi-lane batch, in order");
                visited += part.size();
            });
        check(passes == (width + 7U) / 8U && visited == width && widest <= 8U, "ceil(n / 8) batches of at most 8");
    }
}

// cx-rev57 HIGH 1: a member whose device cut is armed never joins the ungated shared Q8 rows launch; it keeps its own
// gated launch over all of its rows, and only joined members skip the shared prefix.
void q8_shared_members() {
    const std::array<bool, 4> armed{false, true, false, true};
    std::array<bool, 8> joined{};
    joined.fill(true);
    check(strix::spec::draft_q8_shared_members(armed, joined) == 2U, "two unarmed members join");
    check(joined[0] && !joined[1] && joined[2] && !joined[3], "armed members stay out of the shared launch");
    check(strix::spec::draft_q8_member_first_row(true, true, 96U) == 96U, "a joined member starts past the prefix");
    check(strix::spec::draft_q8_member_first_row(true, false, 96U) == 0U, "an armed member runs every row gated");
    check(strix::spec::draft_q8_member_first_row(false, true, 96U) == 0U, "no shared launch: every row per member");
    const std::array<bool, 3> all_armed{true, true, true};
    check(strix::spec::draft_q8_shared_members(all_armed, joined) == 0U, "all armed: no shared launch");
    const std::array<bool, 3> none_armed{};
    check(strix::spec::draft_q8_shared_members(none_armed, joined) == 3U, "none armed: everyone shares (incumbent)");
}

}  // namespace

int main() {
#if defined(_MSC_VER)
    // A failed assertion or abort must fail the test, never open a dialog.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
    declaration();
    switch_values();
    round_preference();
    split_passes();
    split_default();
    q8_shared_members();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "cohort round draft batch tests: PASS\n";
    return EXIT_SUCCESS;
}
