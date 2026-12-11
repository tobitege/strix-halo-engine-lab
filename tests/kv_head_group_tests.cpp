// Host regression for the KV-head group default of the grouped selected-attention kernels (attn_core/kv_head_group.hpp).
// The grouped kernels are bitwise the per-head kernels, so these checks pin the launch choice only: 24 / 2 keeps G 12,
// 16 / 2 (8 query heads per KV head) groups all 8 instead of falling back to the per-head kernels, an explicit
// admitted value or 0 wins, and a value the kernels are not instantiated for falls back to the default.
#include "attn_core/kv_head_group.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using strix::attn_core::kv_head_group;
using strix::attn_core::relative_prefill_kv_group;
// The default the prefill / cohort launchers pass for an unset switch (it was 12 in the prefill launcher, which sent
// 16 / 2 models to the per-head kernels).
constexpr int kUnset = strix::attn_core::kv_head_group_default;
static_assert(kUnset == -1);

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void expect(int requested, unsigned per_kv, unsigned want) {
    const unsigned got = kv_head_group(requested, per_kv);
    require(got == want, "kv_head_group(" + std::to_string(requested) + ", " + std::to_string(per_kv) + ") = " +
        std::to_string(got) + ", want " + std::to_string(want));
}

static_assert(kv_head_group(kUnset, 12U) == 12U);
static_assert(kv_head_group(kUnset, 8U) == 8U);
// Verify-window v2 score group: 12 at 24 / 2, 8 at Qwen4's 16 / 2, 0 where neither divides.
static_assert(strix::attn_core::window_score_group(12U) == 12U);
static_assert(strix::attn_core::window_score_group(24U) == 12U);
static_assert(strix::attn_core::window_score_group(8U) == 8U);
static_assert(strix::attn_core::window_score_group(16U) == 8U);
static_assert(strix::attn_core::window_score_group(6U) == 0U);
static_assert(strix::attn_core::window_score_group(4U) == 0U);
static_assert(strix::attn_core::window_score_group(0U) == 0U);
static_assert(relative_prefill_kv_group(false, true, 128U, 3U) == 1U);
static_assert(relative_prefill_kv_group(true, true, 128U, 3U) == 3U);
static_assert(relative_prefill_kv_group(true, false, 128U, 3U) == 1U);
static_assert(relative_prefill_kv_group(true, true, 256U, 3U) == 1U);
static_assert(relative_prefill_kv_group(true, true, 128U, 4U) == 1U);
} // namespace

int main() {
    try {
        expect(kUnset, 12U, 12U); // 24 query heads / 2 KV heads: unchanged default
        expect(kUnset, 8U, 8U);   // 16 / 2: was the per-head fallback (8 % 12 != 0)
        expect(kUnset, 16U, 8U);
        expect(kUnset, 6U, 6U);
        expect(kUnset, 4U, 4U);
        expect(kUnset, 9U, 3U);
        expect(kUnset, 2U, 2U);
        expect(kUnset, 1U, 0U);   // MHA: nothing to share
        expect(kUnset, 7U, 0U);
        expect(kUnset, 0U, 0U);   // shape not divisible: per_kv reported as 0 by the caller
        expect(0, 8U, 0U);        // explicit per-head kernels
        expect(12, 8U, 12U);      // explicit admitted G is used as given (caller's divisibility check rejects it)
        expect(4, 8U, 4U);
        expect(8, 24U, 8U);
        expect(5, 8U, 8U);        // not instantiated: default
        expect(16, 12U, 12U);
        std::cout << "kv_head_group tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "kv_head_group tests failed: " << e.what() << '\n';
        return 1;
    }
}
