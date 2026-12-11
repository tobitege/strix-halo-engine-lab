// WMMA cohort step admission (core/hc_geometry.hpp cohort_wmma_admitted): the lever is opt-in, the row window is
// kCohortWmmaMinRows..max_rows, and every backend capability fails closed to the incumbent split-K / lane-chain forms.

#include "core/hc_geometry.hpp"

#include <cstdint>
#include <cstdio>

namespace {
namespace hc = strix::core::hc;

constexpr std::uint32_t kMaxRows = 128U;

constexpr hc::CohortWmmaQuery admitted_query(std::uint32_t rows) {
    hc::CohortWmmaQuery q{};
    q.rows = rows;
    q.max_rows = kMaxRows;
    q.requested = true;
    q.fast_wmma = true;
    q.wmma_geometry = true;
    q.wmma_output = true;
    q.q8_weights = true;
    q.scratch_ready = true;
    return q;
}

static_assert(hc::kCohortWmmaMinRows == 12U);
static_assert(!hc::cohort_wmma_admitted(hc::CohortWmmaQuery{}), "the default query (lever off) keeps the incumbent");
static_assert(hc::cohort_wmma_admitted(admitted_query(12U)) && hc::cohort_wmma_admitted(admitted_query(32U)));
static_assert(!hc::cohort_wmma_admitted(admitted_query(11U)) && !hc::cohort_wmma_admitted(admitted_query(129U)));

int failures = 0;
void expect(bool ok, const char* what, std::uint32_t rows) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s rows=%u\n", what, rows);
}

}  // namespace

int main() {
    std::uint32_t admitted = 0;
    for (std::uint32_t rows = 0; rows <= kMaxRows + 8U; ++rows) {
        const bool window = rows >= 12U && rows <= kMaxRows;
        const auto base = admitted_query(rows);
        expect(hc::cohort_wmma_rows(rows, kMaxRows) == window, "row window", rows);
        expect(hc::cohort_wmma_admitted(base) == window, "all capabilities", rows);
        admitted += hc::cohort_wmma_admitted(base) ? 1U : 0U;
        // The lever, the tier and the A/B cycle.
        auto q = base; q.requested = false;
        expect(!hc::cohort_wmma_admitted(q), "lever off", rows);
        q = base; q.fast_wmma = false;
        expect(!hc::cohort_wmma_admitted(q), "tier without the WMMA forms (EXACT)", rows);
        q = base; q.ab_off = true;
        expect(!hc::cohort_wmma_admitted(q), "A/B off cycle", rows);
        // Fail-closed capabilities, one at a time.
        q = base; q.wmma_geometry = false;
        expect(!hc::cohort_wmma_admitted(q), "geometry without a WMMA trait", rows);
        q = base; q.wmma_output = false;
        expect(!hc::cohort_wmma_admitted(q), "FP32 lane-chain output", rows);
        q = base; q.q8_weights = false;
        expect(!hc::cohort_wmma_admitted(q), "weights not Q8_0 / misaligned", rows);
        q = base; q.diagnostic_forms = true;
        expect(!hc::cohort_wmma_admitted(q), "diagnostic form selected", rows);
        q = base; q.captured = true;
        expect(!hc::cohort_wmma_admitted(q), "recorded launch", rows);
        q = base; q.scratch_ready = false;
        expect(!hc::cohort_wmma_admitted(q), "scratch not reserved", rows);
        // A smaller backend bound (the WMMA low image) caps the window.
        q = base; q.max_rows = 16U;
        expect(hc::cohort_wmma_admitted(q) == (rows >= 12U && rows <= 16U), "backend row bound", rows);
        q = base; q.max_rows = 8U;
        expect(!hc::cohort_wmma_admitted(q), "bound below the minimum", rows);
    }
    expect(admitted == kMaxRows - 12U + 1U, "admitted count", admitted);
    if (failures) return 1;
    std::printf("HC_COHORT_WMMA PASS rows=0..%u admitted=%u min=%u\n", kMaxRows + 8U, admitted, hc::kCohortWmmaMinRows);
    return 0;
}
