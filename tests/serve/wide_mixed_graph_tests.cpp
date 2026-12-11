// Host test of STRIX_SERVE_WIDE_MIXED_GRAPHS (default off): a verify-kind mixed pass above the model's verify rows
// gets a padded width class from the shared ladder up to the pass budget (on), and keeps the incumbent clamp (off).
#include "strix/exec/cohort_programs.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/proposal_depth.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
// POSIX test controls, backed by the MSVC process environment on host builds.
#ifdef _WIN32
inline int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }  // callers overwrite
inline int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

namespace {

int failures = 0;

void check(bool ok, const char* what, std::uint32_t rows, std::uint32_t budget) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s rows=%u budget=%u\n", what, rows, budget);
}

}  // namespace

int main() {
    using strix::serve::mixed_graph_capacity;
    using strix::serve::padded_verify_width;
    constexpr std::uint32_t verify_rows = 8U;
    unsetenv("STRIX_SERVE_WIDE_MIXED_GRAPHS");
    check(!strix::serve::wide_mixed_graphs_enabled(), "default off", 0U, 0U);
    // Pad rows of a padded rung: the window table marks every row past the live rows invalid (no step_valid, so no
    // K/V append, no sample, no id) and points them at the first live slot/position (no foreign slot is read).
    namespace ex = strix::exec;
    for (std::uint32_t live = verify_rows + 1U; live <= 512U; ++live) {
        const auto rung = padded_verify_width(live, 512U);
        check(rung >= live && rung <= 512U, "rung holds live rows", live, 512U);
        std::vector<ex::CohortWindow> windows;
        std::vector<std::uint32_t> tokens(live, 7U);
        for (std::uint32_t left = live, slot = 0U; left != 0U; ++slot) {
            const auto rows = left < 8U ? left : 8U;
            windows.push_back({slot, 100U, rows, false});
            left -= rows;
        }
        std::vector<ex::CohortTableRow> table(rung);
        const auto sub = ex::fill_cohort_window_table(table, windows, tokens, 128U, 4096U);
        check(sub.header.active_rows == live && sub.header.width == rung, "header live/rung", live, rung);
        for (std::uint32_t r = live; r < rung; ++r)
            check(table[r].flags == 0U && table[r].token == 0U && table[r].slot == windows.front().slot,
                  "pad row inert", r, rung);
    }
    // The tier binds the default: FAST/TURBO on, EXACT off; an explicit value wins either way.
    strix::serve::bind_wide_mixed_graphs_default(strix::profile::Name::fast);
    check(strix::serve::wide_mixed_graphs_enabled(), "fast default on", 0U, 0U);
    strix::serve::unbind_wide_mixed_graphs_default();
    strix::serve::bind_wide_mixed_graphs_default(strix::profile::Name::turbo);
    check(strix::serve::wide_mixed_graphs_enabled(), "turbo default on", 0U, 0U);
    bool threw = false;
    try { strix::serve::bind_wide_mixed_graphs_default(strix::profile::Name::standard); } catch (const std::logic_error&) { threw = true; }
    check(threw, "second bind with another tier throws", 0U, 0U);
    setenv("STRIX_SERVE_WIDE_MIXED_GRAPHS", "0", 1);
    check(!strix::serve::wide_mixed_graphs_enabled(), "explicit off wins", 0U, 0U);
    unsetenv("STRIX_SERVE_WIDE_MIXED_GRAPHS");
    strix::serve::unbind_wide_mixed_graphs_default();
    strix::serve::bind_wide_mixed_graphs_default(strix::profile::Name::standard);
    check(!strix::serve::wide_mixed_graphs_enabled(), "default tier off", 0U, 0U);
    for (const std::uint32_t budget : {16U, 32U, 64U, 128U, 256U, 512U}) {
        // Non-verify kinds and rows within the verify rows are unchanged by the switch.
        check(mixed_graph_capacity(false, budget, verify_rows, false) == budget, "decode kind keeps budget", 0U, budget);
        check(mixed_graph_capacity(true, budget, verify_rows, false) == verify_rows, "off clamps verify", 0U, budget);
        check(mixed_graph_capacity(true, budget, verify_rows, true) == budget, "on keeps budget", 0U, budget);
        for (std::uint32_t rows = 1U; rows <= budget; ++rows) {
            const auto off = padded_verify_width(rows, mixed_graph_capacity(true, budget, verify_rows, false));
            const auto on = padded_verify_width(rows, mixed_graph_capacity(true, budget, verify_rows, true));
            if (rows <= verify_rows) {
                check(on == off, "narrow pass unchanged", rows, budget);
                continue;
            }
            // Incumbent: no width, the pass ran eagerly (strix-mixed-graph/v1 reason=no_width).
            check(off == 0U, "incumbent no width", rows, budget);
            // Wide: a class that covers the live rows inside the budget (padding rows masked by the table).
            check(on >= rows && on <= budget, "wide class covers rows", rows, budget);
            check(padded_verify_width(on, budget) == on, "wide class is stable", rows, budget);
            const auto shared = strix::exec::CohortProgramPolicy::class_width(rows, budget);
            check(shared >= rows && shared <= budget, "shared class width in budget", rows, budget);
        }
    }
    // C8 drafted pass: 8 anchors x (1 + 7 drafts) = 64 rows at a 64-row budget is its own class.
    check(padded_verify_width(64U, mixed_graph_capacity(true, 64U, verify_rows, true)) == 64U, "c8 full pass", 64U, 64U);
    check(padded_verify_width(9U, mixed_graph_capacity(true, 64U, verify_rows, true)) == 16U, "c8 nine rows", 9U, 64U);
    if (failures != 0) return EXIT_FAILURE;
    std::puts("wide mixed graph tests: ok");
    return EXIT_SUCCESS;
}
