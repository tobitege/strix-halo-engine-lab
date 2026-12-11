// session::kv_page_plan (include/strix/session/kv_page_plan.hpp): the paged split of a visit cache plan.
#include "strix/session/kv_page_plan.hpp"
#include "strix/session/kv_row_append.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {

using Layout = strix::session::VisitCacheLayout<1>;

// Two visits: 0 full attention (width 16), 1 sliding window 64 (width 8), one convolution stream of width 4.
struct Traits {
    using Visit = unsigned;
    static constexpr std::array<unsigned, 2> schedule() { return {0U, 1U}; }
    static constexpr unsigned index(Visit v) { return v; }
    static constexpr bool valid(Visit v) { return v < 2U; }
    static constexpr Layout layout(Visit v, unsigned context, unsigned chunk) {
        return strix::session::make_visit_cache_layout(context, chunk, v == 0U ? 16U : 8U, v == 0U ? 0U : 64U,
                                                       std::array{4U}, 3U);
    }
};
using Plan = strix::session::VisitCachePlan<Traits>;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    const Plan plan(4096, 32);
    const auto p = strix::session::kv_page_plan(plan, 64);
    check(p.paged_bytes_per_position == 16U * 4U, "full visit pages its K+V bytes per position");
    check(p.ring_bytes == plan.visit(1U).kv_elements() * 4U && p.ring_bytes != 0U, "ring visit stays whole");
    check(p.convolution_bytes == plan.convolution_bytes(), "convolution stays whole");
    check(p.layout.page_bytes == 64U * 64U && p.layout.page_tokens == 64U, "page bytes");
    check(p.slot_bytes(4096) == plan.kv_bytes() + plan.convolution_bytes(), "a full slot equals the whole plan");
    check(p.slot_bytes(1) == p.layout.whole_slot_bytes + p.layout.page_bytes, "one position takes one page");
    check(p.slot_bytes(1300) < p.slot_bytes(4096) / 2U, "a short request holds a fraction of the slot");
    // A chunk that reaches the context drops the ring: every visit pages.
    const Plan wide(4096, 4096);
    const auto w = strix::session::kv_page_plan(wide, 64);
    check(w.ring_bytes == 0U && w.slot_bytes(4096) == wide.kv_bytes() + wide.convolution_bytes(), "ring-less plan pages all");
    bool threw = false;
    try {
        (void)strix::session::kv_page_plan(plan, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "zero page tokens refused");
    if (failures != 0) return EXIT_FAILURE;
    std::puts("session kv page plan: PASS");
    return EXIT_SUCCESS;
}
