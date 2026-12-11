// Host contract tests for QSA cache-only query skipping and terminal-layer QSA cone splitting
// (include/strix/qsa_cache_only.hpp).

#include "strix/qsa_cache_only.hpp"

#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {
namespace qco = strix::qsa_cache_only;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

static_assert(qco::kAllInputMatrices == 0x1fU);
static_assert(qco::kCacheOnlyRequiredInputs == 0x1aU);
static_assert(qco::kCacheOnlySkippedInputs == 0x05U);
static_assert(qco::input_skip_mask(true, true) == qco::kCacheOnlySkippedInputs);
static_assert(qco::input_skip_mask(true, false) == 0U);
static_assert(qco::input_skip_mask(false, true) == 0U);
static_assert(qco::input_skip_mask(false, false) == 0U);

// Terminal-layer QSA cone split: cone_first rounded down to the launch grid (256 rows, a multiple of the 32-row
// grid), so neither launch moves a row into another ladder remainder form; the full tail keeps row admission. A
// full tail under the 512-row tiled floor still leaves the tiled form (kTerminalConeGridRows), e.g. 8192 - 7936.
static_assert(qco::kTerminalConeGridRows % 32U == 0U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U) == 7936U);
static_assert(qco::terminal_cone_split_row(16384U, 16256U) == 16128U);
static_assert(qco::terminal_cone_split_row(8192U, 7936U) == 7936U);
static_assert(qco::terminal_cone_split_row(512U, 256U) == 256U);
// Row counts off the 32-row grid (rows % 32 in {8, 16, 24}): the split still lands on the grid, never on cone_first.
static_assert(qco::terminal_cone_split_row(3472U, 3344U) == 3328U);     // rows % 32 == 16
static_assert(qco::terminal_cone_split_row(11664U, 11536U) == 11520U);  // rows % 32 == 16
static_assert(qco::terminal_cone_split_row(8200U, 8072U) == 7936U);     // rows % 32 == 8
static_assert(qco::terminal_cone_split_row(8216U, 8088U) == 7936U);     // rows % 32 == 24
// Nothing to split: a cone that starts inside the first grid group, an empty cone or prefix, unaligned rows.
static_assert(qco::terminal_cone_split_row(32U, 16U) == 0U);
static_assert(qco::terminal_cone_split_row(384U, 248U) == 0U);
static_assert(qco::terminal_cone_split_row(128U, 0U) == 0U);
static_assert(qco::terminal_cone_split_row(128U, 128U) == 0U);
static_assert(qco::terminal_cone_split_row(516U, 300U) == 0U);
// The full tail keeps at least min_chunk_rows; a grid that is not a non-zero multiple of 32 is refused.
static_assert(qco::terminal_cone_split_row(264U, 256U) == 0U);
static_assert(qco::terminal_cone_split_row(272U, 256U) == 256U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U, 32U) == 8064U);
static_assert(qco::terminal_cone_split_row(3472U, 3344U, 32U) == 3328U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U, 0U) == 0U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U, 48U) == 0U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U, 8U) == 0U);

// Every split is on the grid, at or below cone_first, and leaves an admitted tail.
constexpr bool split_contract() {
    for (std::uint32_t rows = 8U; rows <= 2048U; rows += 8U)
        for (std::uint32_t cone_first = 0U; cone_first <= rows; cone_first += 8U)
            for (const std::uint32_t grid : {32U, 256U}) {
                const auto split = qco::terminal_cone_split_row(rows, cone_first, grid);
                if (!split) continue;
                if (split % grid != 0U || split % 32U != 0U || split > cone_first || split >= rows ||
                    rows - split < 16U || (rows - split) % 8U != 0U || cone_first - split >= grid)
                    return false;
            }
    return true;
}
}  // namespace

int main(int argc, char** arguments) {
    expect(!qco::active, "cache_only thread-local starts inactive");
    {
        qco::Scope outer(true);
        expect(qco::active, "outer Scope(true) enables active");
        {
            qco::Scope inner(false);
            expect(!qco::active, "inner Scope(false) disables active for coned tail");
        }
        expect(qco::active, "outer Scope(true) restored after inner Scope exits");
    }
    expect(!qco::active, "cache_only thread-local restored after outer Scope exits");

    // Verify matrix partition covers exactly {index_q, index_k, q, k, v}.
    unsigned covered = 0U;
    for (unsigned m = 0U; m < 5U; ++m) {
        const unsigned bit = 1U << m;
        const bool required = (qco::kCacheOnlyRequiredInputs & bit) != 0U;
        const bool skipped = (qco::kCacheOnlySkippedInputs & bit) != 0U;
        expect(required != skipped, "every QSA input matrix is either required or skipped in cache_only mode");
        covered |= bit;
    }
    expect(covered == qco::kAllInputMatrices, "all 5 QSA input matrices accounted for");

    // The cone and the query skip are opt-in. The ctest entries run this binary three ways: no variables (default),
    // "opt-in" with both set to 1, and "master-off" with both set to 1 under STRIX_QPF2K_DEFAULTS=0.
    const std::string_view mode = argc > 1 ? arguments[1] : "default";
    expect(split_contract(), "terminal cone split is on the launch grid, at or below the cone, with an admitted tail");
    if (mode == "default") {
        expect(qco::enabled(), "STRIX_QSA_CACHE_ONLY defaults on");
        expect(!qco::skip_queries_enabled(), "STRIX_QSA_CACHE_ONLY_SKIP_Q defaults off");
        expect(!qco::terminal_cone_enabled(), "STRIX_QSA_FINAL_CONE defaults off");
        expect(qco::active_input_skip_mask(true) == 0U && qco::active_input_skip_mask(false) == 0U,
               "no input is skipped by default");
    } else if (mode == "opt-in") {
        expect(qco::enabled() && qco::skip_queries_enabled() && qco::terminal_cone_enabled(),
               "STRIX_QSA_CACHE_ONLY_SKIP_Q=1 and STRIX_QSA_FINAL_CONE=1 opt in");
        expect(qco::active_input_skip_mask(true) == qco::kCacheOnlySkippedInputs &&
                   qco::active_input_skip_mask(false) == 0U,
               "the opted-in skip mask names Q and idxQ on cache_only steps only");
    } else if (mode == "master-off") {
        expect(!qco::enabled() && !qco::skip_queries_enabled() && !qco::terminal_cone_enabled(),
               "STRIX_QPF2K_DEFAULTS=0 keeps the cone and the query skip off even when requested");
        expect(qco::active_input_skip_mask(true) == 0U, "no input is skipped under the master off");
    } else {
        std::fprintf(stderr, "unknown mode %s\n", arguments[1]);
        return 2;
    }

    if (failures != 0) return 1;
    std::puts("qsa cache_only tests PASS");
    return 0;
}
