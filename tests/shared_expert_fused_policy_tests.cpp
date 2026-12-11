// Host test of the S1 shared-expert shape policy (include/strix/shared_expert_fused_policy.hpp).
#include "strix/shared_expert_fused_policy.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}
}  // namespace

int main() {
    namespace f = strix::shared_expert_fused;
    static_assert(f::blocks_for(2048U, 8U) == 256U);
    static_assert(f::blocks_for(1025U, 8U) == 129U);
    // Qwen4-35B-A3B: hidden 2048, shared intermediate 512.
    expect(f::rows_per_block(2U * 512U) == 2U, "qwen4 gate+up 1024 rows -> R2 (512 blocks)");
    expect(f::rows_per_block(2048U) == 4U, "qwen4 down 2048 rows -> R4 (512 blocks)");
    // Flash Next: hidden 2560, shared intermediate 640.
    expect(f::rows_per_block(2U * 640U) == 4U, "flash next gate+up 1280 rows -> R4 (320 blocks)");
    expect(f::rows_per_block(2560U) == 8U, "flash next down 2560 rows -> R8 (unchanged)");
    expect(f::rows_per_block(1U) == 2U, "tiny grid -> R2");
    expect(f::rows_per_block(8U * f::kTargetBlocks) == 8U, "large grid keeps R8");
    expect(f::rows_per_block(8U * f::kTargetBlocks - 8U) == 4U, "just below R8 target -> R4");
    expect(f::rows_per_block(4U * f::kTargetBlocks - 4U) == 2U, "just below R4 target -> R2");
    for (unsigned outputs = 1U; outputs < 20000U; ++outputs) {
        const auto r = f::rows_per_block(outputs);
        if (r != 2U && r != 4U && r != 8U) { expect(false, "rows in {2,4,8}"); break; }
        if (f::blocks_for(outputs, r) * r < outputs) { expect(false, "grid covers every row"); break; }
    }
    expect(f::fused_gate_up_eligible(true, true, true, false, 2048U, 512U), "eligible");
    expect(!f::fused_gate_up_eligible(false, true, true, false, 2048U, 512U), "switch off");
    expect(!f::fused_gate_up_eligible(true, false, true, false, 2048U, 512U), "gate not q8");
    expect(!f::fused_gate_up_eligible(true, true, false, false, 2048U, 512U), "up not q8");
    expect(!f::fused_gate_up_eligible(true, true, true, true, 2048U, 512U), "q6 copy owns weights");
    expect(!f::fused_gate_up_eligible(true, true, true, false, 2047U, 512U), "width not multiple of 32");
    expect(!f::fused_gate_up_eligible(true, true, true, false, 2048U, 0U), "empty intermediate");
    if (failures == 0) std::puts("shared_expert_fused_policy_tests PASS");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
