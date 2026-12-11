// Admission of the cohort GDN window tail (include/strix/gdn_cohort_tail.hpp): the fused recurrence + gated norm
// segments launch is taken only where every session would run the same established 2/4/8-row whole-head body that
// the single-window tail admits, with the 8-column recurrence and no dense A8 quantizer in the norm.
#include "strix/gdn_cohort_tail.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <span>

namespace {

int failures = 0;

void expect(bool value, const char* what) {
    if (!value) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::array<std::uint32_t, 8> kEightPairs{2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U};

constexpr strix::gdn::CohortTailQuery admitted(std::span<const std::uint32_t> rows) {
    strix::gdn::CohortTailQuery query{};
    query.segments_launch = true;
    query.head_dim = 128U;
    query.admitted_sizes = strix::gdn::cohort_tail_size_bit(2U);  // default window tail rule: 2 rows
    query.session_rows = rows;
    return query;
}

}  // namespace

int main() {
    using strix::gdn::cohort_tail;
    using strix::gdn::cohort_tail_size_bit;
    static_assert(cohort_tail(admitted(kEightPairs)), "C8 cohort of 2-row sessions is admitted at compile time");

    expect(cohort_tail(admitted(kEightPairs)), "eight 2-row sessions (C8 served round)");
    {
        constexpr std::array<std::uint32_t, 2> two{2U, 2U};
        expect(cohort_tail(admitted(two)), "two 2-row sessions");
    }
    {
        auto query = admitted(kEightPairs);
        query.enabled = false;
        expect(!cohort_tail(query), "STRIX_GDN_COHORT_TAIL=0 keeps the separate launches");
    }
    {
        auto query = admitted(kEightPairs);
        query.segments_launch = false;
        expect(!cohort_tail(query), "per-session part 2 (segments off, tiled, one session) keeps its launches");
    }
    {
        auto query = admitted(kEightPairs);
        query.dense_a8 = true;
        expect(!cohort_tail(query), "dense A8 keeps the quantizing norm launch");
    }
    for (const std::uint32_t columns : {2U, 4U, 16U}) {
        auto query = admitted(kEightPairs);
        query.columns = columns;
        expect(!cohort_tail(query), "non-8-column recurrence keeps its mapping");
    }
    for (const std::uint32_t head_dim : {0U, 64U, 256U}) {
        auto query = admitted(kEightPairs);
        query.head_dim = head_dim;
        expect(!cohort_tail(query), "the whole-head block is 128 lanes of norm");
    }
    {
        auto query = admitted({});
        expect(!cohort_tail(query), "empty cohort");
    }
    {
        // A 4-row session under the default rule (2 rows only): the whole cohort keeps the separate launches.
        constexpr std::array<std::uint32_t, 3> mixed{2U, 4U, 2U};
        expect(!cohort_tail(admitted(mixed)), "4-row session not admitted by the default size rule");
        auto query = admitted(mixed);
        query.admitted_sizes = cohort_tail_size_bit(2U) | cohort_tail_size_bit(4U) | cohort_tail_size_bit(8U);
        expect(!cohort_tail(query), "mixed sizes keep the separate launches (one size per launch)");
        constexpr std::array<std::uint32_t, 3> fours{4U, 4U, 4U};
        auto uniform = admitted(fours);
        uniform.admitted_sizes = query.admitted_sizes;
        expect(cohort_tail(uniform), "uniform 4-row sessions with every size admitted (STRIX_QPERSIST_GDN_TAIL=1)");
        constexpr std::array<std::uint32_t, 2> eights{8U, 8U};
        auto wide = admitted(eights);
        wide.admitted_sizes = query.admitted_sizes;
        expect(cohort_tail(wide), "uniform 8-row sessions with every size admitted");
    }
    {
        // Sizes without an established body (anyseg 1, 3, 5..7) are never fused, whatever the size rule says.
        constexpr std::array<std::uint32_t, 2> odd{2U, 3U};
        auto query = admitted(odd);
        query.admitted_sizes = ~0U;
        expect(!cohort_tail(query), "3-row session has no whole-head form");
        constexpr std::array<std::uint32_t, 1> one{1U};
        auto single = admitted(one);
        single.admitted_sizes = ~0U;
        expect(!cohort_tail(single), "1-row session has no whole-head form");
    }
    {
        auto query = admitted(kEightPairs);
        query.admitted_sizes = 0U;
        expect(!cohort_tail(query), "window tail off (STRIX_QPERSIST_GDN_TAIL=0 or dispatch fuse off)");
    }
    expect(cohort_tail_size_bit(40U) == 0U, "size bit saturates");

    if (failures) return EXIT_FAILURE;
    std::cout << "gdn cohort tail tests passed\n";
    return EXIT_SUCCESS;
}
