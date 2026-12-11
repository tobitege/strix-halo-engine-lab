// Host checks of the shared pre fixture case selection (tests/shared_pre_case_select.hpp): the registered subsets cover
// the whole row matrix exactly once, every spec form selects the expected rows in matrix order, and bad specs refuse.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "shared_pre_case_select.hpp"

namespace {
namespace s = strix::test::shared_pre_cases;
int failures = 0;
void expect(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what);
}
bool refuses(const char* spec) {
    try { static_cast<void>(s::select_rows(spec)); } catch (const std::invalid_argument&) { return true; }
    return false;
}
}  // namespace

int main() {
    std::vector<unsigned> joined;
    for (const auto& subset : s::kSubsets) {
        const auto rows = s::select_rows(subset.name);
        expect(!rows.empty(), "empty subset");
        expect(subset.timeout_seconds > 0U, "subset without a timeout");
        joined.insert(joined.end(), rows.begin(), rows.end());
        std::printf("SHARED_PRE_SUBSET name=%.*s rows=%zu cases=%zu timeout=%u\n", static_cast<int>(subset.name.size()),
            subset.name.data(), rows.size(), rows.size() * s::kKinds * s::kStreams, subset.timeout_seconds);
    }
    expect(joined == std::vector<unsigned>(s::kRows.begin(), s::kRows.end()), "subsets in order do not rebuild the matrix");
    expect(s::select_rows("") == joined && s::select_rows("all") == joined, "all / empty is not the matrix");
    expect(s::select_rows("8192,32,32") == std::vector<unsigned>{32U, 8192U}, "row list not deduplicated in matrix order");
    expect(s::select_rows("1000") == std::vector<unsigned>{1000U}, "single row list");
    expect(refuses("33"), "row outside the matrix accepted");
    expect(refuses("32,"), "trailing comma accepted");
    expect(refuses("wide2"), "unknown subset accepted");
    expect(refuses("-32"), "sign accepted");
    expect(refuses("99999999999"), "overlong number accepted");
    if (failures != 0) { std::fprintf(stderr, "shared pre case select: %d failure(s)\n", failures); return EXIT_FAILURE; }
    std::printf("shared pre case select passed\n");
    return EXIT_SUCCESS;
}
