// Host test of the prompt height rule of the BF16 pretile program (moe_core/grouped_microscaled_rows.hpp,
// pretile_prompt_admitted, STRIX_HIP_MOE_PRETILE_PROMPT):
//  1. decode and verify passes (prefill == false) are never affected, at any height and any override;
//  2. unset override: prompt passes below kPretilePromptMaxRows may take the pretile program, taller ones keep the
//     incumbent tile program;
//  3. override 1 restores the earlier rule (every prompt height), override 0 keeps every prompt pass on tile;
//  4. the boundary sits above the verify and short heights, so the measured verify / short-prompt pretile wins stay.
#include "moe_core/grouped_microscaled_rows.hpp"

#include <cstdio>
#include <initializer_list>

namespace gm = strix::moe_core::grouped_microscaled;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

static_assert(gm::kPretilePromptMaxRows > gm::kPretileDecodeRows);
static_assert(gm::kPretilePromptMaxRows > gm::kSparseDecodeRows);
static_assert(gm::pretile_prompt_admitted(gm::kPretilePromptMaxRows - 1U, true));
static_assert(!gm::pretile_prompt_admitted(gm::kPretilePromptMaxRows, true));

}  // namespace

int main() {
    constexpr unsigned top = gm::kPretilePromptMaxRows;
    for (const unsigned rows : {1U, 8U, 9U, 64U, 65U, 255U, 256U, 1023U, 1024U, 4096U, 8192U, 32768U}) {
        for (const int forced : {-1, 0, 1})
            check(gm::pretile_prompt_admitted(rows, false, forced), "decode/verify passes are never affected");
        check(gm::pretile_prompt_admitted(rows, true) == (rows < top), "unset: height rule");
        check(gm::pretile_prompt_admitted(rows, true, 1), "override 1: every prompt height");
        check(!gm::pretile_prompt_admitted(rows, true, 0), "override 0: no prompt pass");
    }
    check(gm::pretile_prompt_admitted(gm::kPretileDecodeRows, true), "verify-height prompt passes keep pretile");
    check(gm::pretile_prompt_admitted(2048U, true), "2,048-row prompt pieces keep pretile (measured faster)");
    check(!gm::pretile_prompt_admitted(4096U, true), "4,096-row prompt pieces take the tile program");
    check(!gm::pretile_prompt_admitted(8192U, true), "8,192-row prompt pieces take the tile program");
    if (failures != 0) return 1;
    std::printf("pretile prompt rule: tile from %u prompt rows, decode/verify unaffected, overrides ok\n", top);
    return 0;
}
