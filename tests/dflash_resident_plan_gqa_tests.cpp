// Host unit tests for generalized DFlash ResidentPlan GQA geometry (group=4 Inkling2 and group=8 Qwen4 16Q/2KV).
#include "attn_core/split_kv_window_decode.hpp"
#include "spec/dflash/resident_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, what);
}

strix::spec::dflash::Config make_base_config() {
    strix::spec::dflash::Config c;
    c.hidden = 2048U;
    c.head_dim = 128U;
    c.intermediate = 6144U;
    c.layers = 5U;
    c.vocab = 248320U;
    c.block = 8U;
    c.window = 2048U;
    c.embed_scale = 1.0F;
    c.target_layers = {19U, 23U, 27U, 31U, 35U};
    return c;
}

void test_gqa4_inkling_plan() {
    using namespace strix::spec::dflash;
    auto c = make_base_config();
    c.hidden = 4608U;
    c.heads = 32U;
    c.kv_heads = 8U;
    c.vocab = 200058U;
    c.conv_group = 16U;
    c.conv_taps = 2U;
    c.selector_rank = 16U;
    c.selector_top_k = 16U;

    const ResidentPlan plan(c, 200058U, 128U, 16U, true);
    check(ResidentPlan::supports_group(4U), "group=4 is supported");
    check(plan.group == 4U, "Inkling2 32Q/8KV resolves to group=4");
    check(plan.block == 8U && plan.max_drafts() == 7U, "Inkling2 block=8 max_drafts=7");
    check(plan.query_width == 4096U && plan.kv_width == 1024U, "Inkling2 Q/KV widths");
    check(plan.delta_width == 1152U && plan.top_k == 16U && plan.ring_slots() == 2056U,
          "Inkling2 delta_width, top_k and ring_slots");
    check(strix::attn_core::split_kv_window::admits(plan.block, plan.window, plan.group),
          "split-KV window attention admits group=4");
}

void test_gqa8_qwen4_plan() {
    using namespace strix::spec::dflash;
    auto c = make_base_config();
    c.heads = 16U;
    c.kv_heads = 2U;
    c.block = 16U;
    c.window = 2048U;
    c.conv_group = 0U;
    c.conv_taps = 0U;
    c.selector_rank = 0U;
    c.selector_top_k = 0U;

    const ResidentPlan plan(c, 98304U, 256U, 16U, true);
    check(ResidentPlan::supports_group(8U), "group=8 is supported");
    check(plan.group == 8U, "Qwen4 16Q/2KV resolves to group=8");
    check(plan.block == 16U && plan.max_drafts() == 15U, "Qwen4 block=16 max_drafts=15");
    check(plan.query_width == 2048U && plan.kv_width == 256U, "Qwen4 Q/KV widths");
    check(plan.delta_width == 0U && plan.top_k == 1U && plan.ring_slots() == 2064U,
          "Qwen4 delta_width, top_k and ring_slots");
    check(plan.attention_window() == 2048U, "row_window attention_window preserves full window");
    check(strix::attn_core::split_kv_window::admits(plan.block, plan.window, plan.group),
          "split-KV window attention admits group=8 (16 / 8 = 2 rows per program)");

    // Also verify block=8 and block=4 under GQA=8 (asymmetric 3-gear burst B in {4, 8, 16}).
    for (const unsigned b : {4U, 8U, 16U}) {
        auto cb = c;
        cb.block = b;
        const ResidentPlan pb(cb, 98304U, 256U, 16U, true);
        check(pb.group == 8U && pb.max_drafts() == b - 1U && pb.ring_slots() == 2048U + b,
              "GQA=8 supports B in {4, 8, 16}");
        check(strix::attn_core::split_kv_window::admits(pb.block, pb.window, pb.group),
              "split-KV window admits GQA=8 for B in {4, 8, 16}");
    }
}

void test_invalid_gqa_geometries() {
    using namespace strix::spec::dflash;
    auto c = make_base_config();
    c.heads = 16U;
    c.kv_heads = 2U;

    auto zero_kv = c;
    zero_kv.kv_heads = 0U;
    expect_throws([&] { (void)ResidentPlan(zero_kv, 98304U, 256U, 16U, true); },
                  "kv_heads=0 rejected");

    auto zero_q = c;
    zero_q.heads = 0U;
    expect_throws([&] { (void)ResidentPlan(zero_q, 98304U, 256U, 16U, true); },
                  "heads=0 rejected");

    auto non_div = c;
    non_div.heads = 15U;
    non_div.kv_heads = 2U;
    expect_throws([&] { (void)ResidentPlan(non_div, 98304U, 256U, 16U, true); },
                  "non-divisible heads/kv_heads rejected");

    for (const unsigned bad_group : {1U, 2U, 3U, 6U, 16U}) {
        auto bad = c;
        bad.kv_heads = 2U;
        bad.heads = 2U * bad_group;
        check(!ResidentPlan::supports_group(bad_group), "unsupported group flagged false");
        expect_throws([&] { (void)ResidentPlan(bad, 98304U, 256U, 16U, true); },
                      "unsupported GQA group rejected");
    }
}

}  // namespace

int main() {
    test_gqa4_inkling_plan();
    test_gqa8_qwen4_plan();
    test_invalid_gqa_geometries();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("dflash resident plan gqa: PASS");
    return EXIT_SUCCESS;
}
