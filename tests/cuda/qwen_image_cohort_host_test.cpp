// Host test of the CUDA Qwen image prompt scheduling rule (strix/cuda/qwen_image_cohort.hpp): a session below its image
// prompt's boundary prefills and decodes alone; text sessions and image sessions past the boundary share windows.
#include "strix/cuda/qwen_image_cohort.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace qic = strix::cuda::qwen_image_cohort;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
using Windows = std::vector<std::vector<std::size_t>>;
Windows split(const std::vector<std::uint64_t>& boundary, const std::vector<std::uint64_t>& position) {
    return qic::windows(boundary, position);
}
}  // namespace

int main() {
    // text cohort: one window, in order
    check(split({0, 0, 0}, {10, 20, 30}) == Windows{{0, 1, 2}}, "text cohort stays one window");
    // an image session past its boundary joins the shared window
    check(split({0, 100, 0}, {10, 100, 30}) == Windows{{0, 1, 2}}, "image session at its boundary is native");
    check(split({0, 100, 0}, {10, 250, 30}) == Windows{{0, 1, 2}}, "image session past its boundary is native");
    // an image session below its boundary (pool-group rounding past the prompt) runs alone, after the shared window
    check(split({0, 128, 0}, {10, 120, 30}) == Windows{{0, 2}, {1}}, "image session below its boundary runs alone");
    // two image sessions below their boundaries: each alone; no shared window when nothing else decodes
    check(split({64, 128}, {60, 127}) == Windows{{0}, {1}}, "two image sessions below: two solo windows");
    check(split({64, 0, 128, 0}, {60, 5, 127, 9}) == Windows{{1, 3}, {0}, {2}}, "mixed cohort: text shared, images solo");
    // a lone session is one window either way
    check(split({128}, {10}) == Windows{{0}}, "lone image session");
    check(split({}, {}).empty(), "empty cohort");
    // prompt groups: a chunk from below the boundary is not groupable; from the boundary on it is
    check(qic::groupable(0, 0), "text chunk groupable");
    check(!qic::groupable(256, 0) && !qic::groupable(256, 255), "image chunk below the boundary runs alone");
    check(qic::groupable(256, 256) && qic::groupable(256, 1000), "image chunk from the boundary groups");
    check(qic::below(1, 0) && !qic::below(0, 0), "below");
    bool threw = false;
    try { (void)split({1, 2}, {1}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "count mismatch throws");
    if (failures) return EXIT_FAILURE;
    std::puts("qwen_image_cohort_host_test: PASS");
    return EXIT_SUCCESS;
}
