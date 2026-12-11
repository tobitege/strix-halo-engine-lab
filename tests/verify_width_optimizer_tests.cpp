// Host unit tests for VerifyWidthOptimizer (include/strix/spec/verify_width_optimizer.hpp).
#include "strix/spec/verify_width_optimizer.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol; }

template <class Fn>
void expect_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

// Test configuration: stand-ins for what a model's drafter policy, the capability table and a
// load-time calibration supply. None of these values is a shipped default.
strix::spec::OnlineStepCostModel::Config cost_config(double base_ms, double per_row_ms, double per_ctx_ms,
                                                     double draft_ms) {
    strix::spec::OnlineStepCostModel::Config cfg;
    cfg.ema_alpha = 0.05;
    cfg.width_bucket_count = 11U;
    cfg.width_buckets = {1U, 2U, 4U, 8U, 12U, 16U, 20U, 24U, 32U, 48U, 64U, 0U};
    cfg.ctx_anchor_count = 5U;
    cfg.ctx_anchors = {0U, 4U, 16U, 64U, 256U, 0U};
    cfg.shape_base_ms = base_ms;
    cfg.shape_per_row_ms = per_row_ms;
    cfg.shape_per_ctx_block_ms = per_ctx_ms;
    cfg.draft_ms = draft_ms;
    return cfg;
}

strix::spec::MicroTreeConfig tree_config() {
    strix::spec::MicroTreeConfig cfg;
    cfg.max_total_rows = 16U;
    cfg.min_free_rows = 2U;
    cfg.max_branch_rows = 3U;
    cfg.max_log_margin = 1.4;
    cfg.min_top2_mass = 0.65;
    return cfg;
}

strix::spec::BurstHysteresisConfig burst_config(std::uint32_t promote, std::uint32_t hold) {
    strix::spec::BurstHysteresisConfig cfg;
    cfg.b8_to_b16_promote = promote;
    cfg.b16_hold_min = hold;
    cfg.b4_enter_ema = 1.8;
    cfg.b4_recover_min = 3U;
    cfg.ema_alpha = 0.30;
    cfg.initial_ema = 3.0;
    return cfg;
}

strix::spec::VerifyWidthOptimizer make_optimizer(const strix::spec::OnlineStepCostModel& cost) {
    return strix::spec::VerifyWidthOptimizer(cost, strix::spec::LogisticSurvivalModel{}, tree_config());
}

void test_survival_is_the_mtp_schedule() {
    using namespace strix::spec;
    const LogisticSurvivalModel model;
    check(model.bias == MtpDraftSchedule{}.bias, "survival bias starts at the schedule's own value");
    // Bitwise the schedule's survival at every step when no tail decay is set: one implementation.
    for (std::uint32_t step = 0U; step < kVerifyOptMaxDepth; ++step) {
        for (const float p1 : {0.15F, 0.50F, 0.85F, 0.98F}) {
            for (const float p2 : {0.01F, 0.08F, 0.25F}) {
                if (p2 > p1) continue;
                check(MtpDraftSchedule::survival(model.bias, step, p1, p2) == model.step_survival(step, p1, p2),
                      "LogisticSurvivalModel is MtpDraftSchedule::survival");
                check(LogisticSurvivalModel::log_margin(p1, p2) == MtpDraftSchedule::margin(p1, p2),
                      "log_margin is MtpDraftSchedule::margin");
            }
        }
    }
    // With a positive tail_step_slope, deeper slots decay monotonically for equal confidence.
    LogisticSurvivalModel decaying;
    decaying.tail_step_slope = 0.05;
    check(decaying.step_survival(2U, 0.9F, 0.05F) == model.step_survival(2U, 0.9F, 0.05F),
          "tail decay leaves steps 0..2 on the schedule");
    double prev = decaying.step_survival(2U, 0.9F, 0.05F);
    for (std::uint32_t step = 3U; step < kVerifyOptMaxDepth; ++step) {
        const double cur = decaying.step_survival(step, 0.9F, 0.05F);
        check(cur < prev && cur > 0.0 && cur < 1.0, "deep-slot tail decay is strictly decreasing");
        prev = cur;
    }
    // A NaN probability predicts no survival instead of propagating.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(model.step_survival(0U, nan, 0.1F) == 0.0 && model.step_survival(1U, 0.9F, nan) == 0.0,
          "NaN probability gives survival 0");
}

void test_unset_configs_are_rejected() {
    using namespace strix::spec;
    expect_throws([] { (void)OnlineStepCostModel(OnlineStepCostModel::Config{}); }, "unset cost config rejected");
    expect_throws([] { (void)AsymmetricBurstController(BurstHysteresisConfig{}); }, "unset burst config rejected");
    const OnlineStepCostModel cost(cost_config(1.0, 0.1, 0.01, 0.1));
    expect_throws([&] { (void)VerifyWidthOptimizer(cost, LogisticSurvivalModel{}, MicroTreeConfig{}); },
                  "unset micro-tree config rejected");
    auto bad = cost_config(1.0, 0.1, 0.01, 0.1);
    bad.shape_base_ms = 0.0;
    expect_throws([&] { (void)OnlineStepCostModel(bad); }, "cost shape without a base rejected");
    bad = cost_config(1.0, 0.1, 0.01, 0.1);
    bad.width_buckets[3] = 4U;
    expect_throws([&] { (void)OnlineStepCostModel(bad); }, "non-ascending width buckets rejected");
}

void test_online_ema_piecewise_cost_model() {
    using namespace strix::spec;

    OnlineStepCostModel model(cost_config(1.0, 0.05, 0.005, 0.15));
    check(!model.calibrated() && near(model.shape_scale(), 1.0), "fresh model is uncalibrated at scale 1");

    check(model.bucket_for_rows(1U) == 1U && model.bucket_for_rows(3U) == 4U &&
              model.bucket_for_rows(15U) == 16U && model.bucket_for_rows(24U) == 24U &&
              model.bucket_for_rows(64U) == 64U && model.bucket_for_rows(100U) == 64U,
          "width buckets snap upward and clamp to max bucket");

    // First observation initializes anchor directly; subsequent observations smooth with alpha = 0.05.
    model.observe_verify_ms(8U, 0U, 10.0);
    check(model.calibrated(), "one observation calibrates the model");
    check(near(model.predict_verify_ms(8U, 0U), 10.0), "first observation seeds anchor directly");
    model.observe_verify_ms(8U, 0U, 12.0);
    check(near(model.predict_verify_ms(8U, 0U), 10.1), "second observation applies alpha=0.05 EMA");
    check(model.verify_samples(8U, 0U) == 2ULL, "sample counter increments");

    // Seed piecewise context anchors for bucket M=16.
    model.seed_verify_ms(16U, 0U, 14.0);
    model.seed_verify_ms(16U, 4U, 15.0);
    model.seed_verify_ms(16U, 16U, 18.0);
    model.seed_verify_ms(16U, 64U, 30.0);
    model.seed_verify_ms(16U, 256U, 78.0);

    // Midpoint interpolation between ctx=16 (18.0) and ctx=64 (30.0) at ctx=40 -> 24.0.
    check(near(model.predict_verify_ms(16U, 40U), 24.0, 1e-9), "piecewise linear interpolation across ctx_blocks");
    // Extrapolation above top anchor ctx=256 (slope = (78 - 30)/(256 - 64) = 0.25 ms/block): ctx=356 -> 103.0.
    check(near(model.predict_verify_ms(16U, 356U), 103.0, 1e-9), "linear extrapolation above top ctx anchor");

    // Invalid observations are ignored safely.
    const double before = model.predict_verify_ms(16U, 0U);
    const double scale_before = model.shape_scale();
    model.observe_verify_ms(16U, 0U, -1.0);
    model.observe_verify_ms(16U, 0U, 0.0);
    model.observe_verify_ms(16U, 0U, std::numeric_limits<double>::quiet_NaN());
    model.observe_verify_ms(0U, 0U, 5.0);
    check(near(model.predict_verify_ms(16U, 0U), before) && near(model.shape_scale(), scale_before),
          "invalid verify observations are ignored");
    expect_throws([&] { model.seed_verify_ms(16U, 0U, 0.0); }, "non-positive seed rejected");

    // Draft and overhead EMA tracking.
    model.observe_draft_ms(2.0);
    model.observe_draft_ms(4.0);
    check(near(model.draft_ema_ms(), 2.1), "draft EMA tracks with alpha=0.05");
    model.observe_overhead_ms(0.5);
    check(near(model.predict_round_ms(16U, 40U), 24.0 + 2.1 + 0.5, 1e-9),
          "predict_round_ms combines verify + draft + overhead");

    model.reset();
    check(!model.calibrated() && model.verify_samples(8U, 0U) == 0ULL && near(model.predict_verify_ms(1U, 0U), 1.0),
          "reset returns every cell to the configured shape");
}

// One measurement must move the widths that were never measured: they follow the configured shape
// at the measured scale, so the optimizer cannot prefer a width only because nobody timed it.
void test_unmeasured_cells_follow_the_measured_scale() {
    using namespace strix::spec;

    OnlineStepCostModel model(cost_config(1.0, 0.05, 0.005, 0.15));
    // Shape at 8 rows, ctx 0 = 1 + 0.05 * 7 = 1.35. A 30 ms sample gives scale 30 / 1.35.
    model.observe_verify_ms(8U, 0U, 30.0);
    const double scale = 30.0 / 1.35;
    check(near(model.shape_scale(), scale, 1e-9), "scale is measured / shape");
    check(near(model.predict_verify_ms(8U, 0U), 30.0), "the measured cell reports its measurement");
    check(near(model.predict_verify_ms(1U, 0U), 1.0 * scale, 1e-9) &&
              near(model.predict_verify_ms(16U, 0U), (1.0 + 0.05 * 15.0) * scale, 1e-9) &&
              near(model.predict_verify_ms(64U, 0U), (1.0 + 0.05 * 63.0) * scale, 1e-9),
          "unmeasured widths scale with the measurement");
    check(model.predict_verify_ms(4U, 0U) < 30.0 && model.predict_verify_ms(12U, 0U) > 30.0 &&
              model.predict_verify_ms(16U, 0U) > model.predict_verify_ms(12U, 0U),
          "predictions stay ordered by width around the measured cell");
    check(model.predict_verify_ms(16U, 0U) > 20.0, "an unmeasured wider launch is not priced at the configured figure");

    // A second cell's own measurement overrides the scaled shape for that cell only.
    model.observe_verify_ms(16U, 0U, 33.0);
    check(near(model.predict_verify_ms(16U, 0U), 33.0), "a measured cell uses its own EMA");
    check(model.verify_samples(12U, 0U) == 0ULL && model.predict_verify_ms(12U, 0U) > 30.0,
          "other cells stay on the scaled shape");
}

void test_solo_width() {
    using namespace strix::spec;

    const OnlineStepCostModel cost(cost_config(10.0, 0.5, 0.02, 1.5));
    const auto opt = make_optimizer(cost);

    // High-confidence 15-slot span selects full depth 15 (16 verify rows).
    LaneDraftCandidates strong;
    strong.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        strong.p1[j] = 0.995F;
        strong.p2[j] = 0.002F;
    }
    const auto d_strong = opt.optimize_solo(strong, 2U);
    check(d_strong.draft_count == 15U && d_strong.verify_rows == 16U,
          "high-confidence 15-slot span selects full depth 15");
    check(d_strong.expected_tokens > 6.5 &&
              near(d_strong.tokens_per_ms, d_strong.expected_tokens / d_strong.predicted_round_ms, 1e-15),
          "decision reports its own ratio");

    // Very weak span collapses.
    LaneDraftCandidates weak;
    weak.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        weak.p1[j] = 0.08F;
        weak.p2[j] = 0.07F;
    }
    const auto d_weak = opt.optimize_solo(weak, 2U);
    check(d_weak.draft_count < d_strong.draft_count && d_weak.draft_count <= 2U,
          "low-confidence span collapses verify width");

    // max_admitted and count cap the depth; zero candidates give the anchor alone.
    LaneDraftCandidates capped = strong;
    capped.max_admitted = 5U;
    check(opt.optimize_solo(capped, 2U).draft_count == 5U, "per-lane cap respected");
    const auto none = opt.optimize_solo(LaneDraftCandidates{}, 2U);
    check(none.draft_count == 0U && none.verify_rows == 1U && near(none.expected_tokens, 1.0) &&
              near(none.predicted_round_ms, cost.predict_round_ms(1U, 2U)),
          "no candidates: anchor row only");

    // Reference: survival recomputed here from MtpDraftSchedule, every depth enumerated.
    std::mt19937 rng(0xC4B05U);
    std::uniform_real_distribution<float> p_dist(0.05F, 0.99F);
    std::uniform_real_distribution<float> r_dist(0.01F, 0.95F);
    std::uniform_int_distribution<std::uint32_t> ctx_dist(0U, 256U);
    for (int tc = 0; tc < 300; ++tc) {
        LaneDraftCandidates cand;
        cand.count = 15U;
        for (std::uint32_t j = 0U; j < 15U; ++j) {
            cand.p1[j] = p_dist(rng);
            cand.p2[j] = cand.p1[j] * r_dist(rng);
        }
        const std::uint32_t ctx = ctx_dist(rng);
        const auto sol = opt.optimize_solo(cand, ctx);

        double best_rate = -1.0;
        std::uint32_t best_d = 0U;
        double cum = 1.0;
        double exp_tok = 1.0;
        for (std::uint32_t d = 0U; d <= 15U; ++d) {
            if (d > 0U) {
                cum *= MtpDraftSchedule::survival(MtpDraftSchedule{}.bias, d - 1U, cand.p1[d - 1U], cand.p2[d - 1U]);
                exp_tok += cum;
            }
            const double rate = exp_tok / cost.predict_round_ms(1U + d, ctx);
            if (rate > best_rate) {
                best_rate = rate;
                best_d = d;
            }
        }
        check(near(sol.tokens_per_ms, best_rate, 1e-12) && sol.draft_count == best_d,
              "solo decision is the enumerated maximum (smallest depth on ties)");
        if (failures != 0) break;
    }

    // NaN candidates never reach a comparison: the span is cut at the bad row.
    LaneDraftCandidates poisoned = strong;
    poisoned.p1[4] = std::numeric_limits<float>::quiet_NaN();
    const auto d_nan = opt.optimize_solo(poisoned, 2U);
    check(d_nan.draft_count <= 4U && std::isfinite(d_nan.tokens_per_ms) && std::isfinite(d_nan.expected_tokens),
          "NaN probability cuts the span and keeps the decision finite");

    // One measured width must not make unmeasured wider launches look cheap: with 8 rows measured
    // at 30 ms and everything else unmeasured, a weak span is not widened.
    OnlineStepCostModel one_sample(cost_config(1.0, 0.05, 0.005, 0.15));
    one_sample.observe_verify_ms(8U, 0U, 30.0);
    LaneDraftCandidates middling;
    middling.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        middling.p1[j] = 0.30F;
        middling.p2[j] = 0.25F;
    }
    check(make_optimizer(one_sample).optimize_solo(middling, 0U).draft_count <= 3U,
          "weak span stays narrow when only one width was measured");
}

void test_cohort_width() {
    using namespace strix::spec;

    const OnlineStepCostModel cost(cost_config(12.0, 0.7, 0.01, 1.8));
    const auto opt = make_optimizer(cost);

    // 1. C = 1 cohort is the solo decision.
    LaneDraftCandidates solo_c;
    solo_c.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        solo_c.p1[j] = std::max(0.2F, 0.96F - 0.05F * static_cast<float>(j));
        solo_c.p2[j] = 0.03F;
    }
    const auto solo_res = opt.optimize_solo(solo_c, 8U);
    const std::array<LaneDraftCandidates, 1> one_lane{solo_c};
    const auto cohort1_res = opt.optimize_cohort(one_lane, 8U, 16U);
    check(cohort1_res.lanes == 1U && cohort1_res.total_drafts == solo_res.draft_count &&
              cohort1_res.lane_drafts[0] == solo_res.draft_count && cohort1_res.padding_rows == 0U &&
              cohort1_res.width_admitted && near(cohort1_res.tokens_per_ms, solo_res.tokens_per_ms, 1e-12),
          "C=1 cohort matches the solo decision");

    // 2. Heterogeneous C = 4 cohort: 2 confident lanes + 2 uncertain lanes, checked against every
    //    (d0, d1, d2, d3) in [0..5]^4. This enumerates per-lane tuples, which the optimizer does not.
    std::array<LaneDraftCandidates, 4> c4{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        c4[i].count = 5U;
        c4[i].max_admitted = 5U;
        const bool confident = (i < 2U);
        for (std::uint32_t j = 0U; j < 5U; ++j) {
            c4[i].p1[j] = confident ? 0.97F : 0.22F;
            c4[i].p2[j] = confident ? 0.01F : 0.19F;
        }
    }
    const auto sol_c4 = opt.optimize_cohort(c4, 4U, 24U);
    check(sol_c4.lane_drafts[0] > sol_c4.lane_drafts[2] && sol_c4.lane_drafts[1] > sol_c4.lane_drafts[3],
          "C=4 allocates more drafts to confident lanes than uncertain lanes");

    std::array<std::array<double, 6>, 4> pref{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        pref[i][0] = 0.0;
        double cum = 1.0;
        for (std::uint32_t j = 0U; j < 5U; ++j) {
            cum *= MtpDraftSchedule::survival(MtpDraftSchedule{}.bias, j, c4[i].p1[j], c4[i].p2[j]);
            pref[i][j + 1U] = pref[i][j] + cum;
        }
    }
    double brute_best_rate = -1.0;
    for (std::uint32_t d0 = 0U; d0 <= 5U; ++d0)
        for (std::uint32_t d1 = 0U; d1 <= 5U; ++d1)
            for (std::uint32_t d2 = 0U; d2 <= 5U; ++d2)
                for (std::uint32_t d3 = 0U; d3 <= 5U; ++d3) {
                    const std::uint32_t m = 4U + d0 + d1 + d2 + d3;
                    if (m > 24U) continue;
                    const double exp_tok = 4.0 + pref[0][d0] + pref[1][d1] + pref[2][d2] + pref[3][d3];
                    const double rate = exp_tok / cost.predict_round_ms(m, 4U);
                    if (rate > brute_best_rate) brute_best_rate = rate;
                }
    check(near(sol_c4.tokens_per_ms, brute_best_rate, 1e-10),
          "cohort decision matches the per-lane tuple enumeration on C=4");

    // 3. C = 8 cohort with allowed widths {16, 24} and per-lane cap 5.
    std::array<LaneDraftCandidates, 8> c8{};
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        c8[i].count = 7U;
        c8[i].max_admitted = 5U;
        const bool hot = (i < 4U);
        for (std::uint32_t j = 0U; j < 7U; ++j) {
            c8[i].p1[j] = hot ? 0.96F : 0.30F;
            c8[i].p2[j] = hot ? 0.02F : 0.22F;
        }
    }
    const std::array<std::uint32_t, 2> buckets{16U, 24U};
    const auto sol_c8 = opt.optimize_cohort(c8, 4U, 32U, buckets);
    check(sol_c8.total_verify_rows == 16U || sol_c8.total_verify_rows == 24U,
          "C=8 cohort respects allowed widths {16, 24}");
    std::uint32_t sum_d = 0U;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        check(sol_c8.lane_drafts[i] <= 5U, "C=8 per-lane draft cap respected");
        sum_d += sol_c8.lane_drafts[i];
    }
    check(sum_d == sol_c8.total_drafts && 8U + sum_d + sol_c8.padding_rows == sol_c8.total_verify_rows,
          "C + sum(d_i) + padding == launch width");
    double uniform_exp = 8.0;
    for (std::uint32_t i = 0U; i < 8U; ++i)
        uniform_exp += opt.survival_model().step_survival(0U, c8[i].p1[0], c8[i].p2[0]);
    const double uniform_rate = uniform_exp / cost.predict_round_ms(16U, 4U);
    check(sol_c8.tokens_per_ms > uniform_rate, "variable d_i beats uniform d=1 on heterogeneous lanes");
    // Caller order of the allowed widths does not matter.
    const std::array<std::uint32_t, 2> reversed{24U, 16U};
    const auto sol_rev = opt.optimize_cohort(c8, 4U, 32U, reversed);
    check(sol_rev.total_verify_rows == sol_c8.total_verify_rows && sol_rev.total_drafts == sol_c8.total_drafts,
          "allowed widths are order-independent");

    // 4. Small pool: allowed {16, 24}, C = 2, only 6 draft candidates. The launch width is still an
    //    allowed one (never 8); unfilled rows are padding and the round is priced at the full width.
    std::array<LaneDraftCandidates, 2> c2{};
    for (auto& lane : c2) {
        lane.count = 3U;
        for (std::uint32_t j = 0U; j < 3U; ++j) {
            lane.p1[j] = 0.97F;
            lane.p2[j] = 0.01F;
        }
    }
    const auto sol_small = opt.optimize_cohort(c2, 4U, 32U, buckets);
    check(sol_small.width_admitted && sol_small.total_verify_rows == 16U && sol_small.total_drafts == 6U &&
              sol_small.padding_rows == 8U && sol_small.lane_drafts[0] == 3U && sol_small.lane_drafts[1] == 3U,
          "small pool keeps an allowed width and reports padding rows");
    check(near(sol_small.predicted_round_ms, cost.predict_round_ms(16U, 4U)),
          "padded launch is priced at its full width");

    // 5. No allowed width in [C, max_total_rows]: anchors only, flagged.
    const std::array<std::uint32_t, 2> too_wide{48U, 64U};
    const auto sol_none = opt.optimize_cohort(c2, 4U, 32U, too_wide);
    check(!sol_none.width_admitted && sol_none.total_verify_rows == 2U && sol_none.total_drafts == 0U &&
              sol_none.padding_rows == 0U,
          "no admitted width: anchors only and width_admitted = false");

    // 6. NaN probabilities: defined ordering, finite decision, the poisoned lane is cut at the bad row.
    auto c8_nan = c8;
    c8_nan[0].p1[1] = std::numeric_limits<float>::quiet_NaN();
    c8_nan[5].p2[0] = std::numeric_limits<float>::quiet_NaN();
    const auto sol_nan = opt.optimize_cohort(c8_nan, 4U, 64U);
    check(std::isfinite(sol_nan.tokens_per_ms) && std::isfinite(sol_nan.expected_tokens) &&
              sol_nan.lane_drafts[0] <= 5U && sol_nan.total_verify_rows <= 64U,
          "NaN probabilities keep the cohort decision finite");

    expect_throws([&] { (void)opt.optimize_cohort(std::span<const LaneDraftCandidates>{}, 0U); },
                  "empty cohort rejected");
    expect_throws([&] { (void)opt.optimize_cohort(c8, 0U, 4U); }, "max_total_rows below C rejected");
}

void test_solo_micro_tree_trigger() {
    using namespace strix::spec;

    // Width buckets 1, 2, 4, 8, 12, 16: the rows a branch may use are those of the priced bucket.
    const auto opt = make_optimizer(OnlineStepCostModel(cost_config(1.0, 0.05, 0.005, 0.15)));
    LaneDraftCandidates cand;
    cand.count = 8U;
    // Step 0: confident (margin = log(0.95/0.02) = 3.86 >= 1.4)
    cand.p1[0] = 0.95F;
    cand.p2[0] = 0.02F;
    // Step 1: eligible pivot (margin = log(0.55/0.25) = 0.788 < 1.4, mass = 0.80 > 0.65)
    cand.p1[1] = 0.55F;
    cand.p2[1] = 0.25F;
    // Step 2: smaller margin, eligible (margin = log(0.45/0.35) = 0.251, mass = 0.80)
    cand.p1[2] = 0.45F;
    cand.p2[2] = 0.35F;
    // Step 3: diffuse, ineligible (mass = 0.40 <= 0.65)
    cand.p1[3] = 0.22F;
    cand.p2[3] = 0.18F;
    for (std::uint32_t j = 4U; j < 8U; ++j) {
        cand.p1[j] = 0.92F;
        cand.p2[j] = 0.03F;
    }

    // 4 drafts -> w = 5 rows -> priced bucket 8, free = 3 -> 3-row branch at pivot_step = 2.
    const auto plan = opt.plan_solo_micro_tree(cand, 4U);
    check(plan.active && plan.main_rows == 5U && plan.priced_rows == 8U && plan.free_rows == 3U,
          "micro-tree activates inside the 8-row bucket with 3 free rows");
    check(plan.pivot_step == 2U && plan.branch_rows == 3U && plan.total_rows == 8U,
          "micro-tree chooses the smallest-margin eligible pivot and fills a 3-row branch");
    check(plan.pivot_log_margin < 1.4 && plan.pivot_top2_mass > 0.65,
          "pivot satisfies the configured margin and mass thresholds");
    // Main chain: 0 (root), 1->0, 2->1, 3->2, 4->3. Branch at pivot 2: 5->2, 6->5, 7->6.
    check(plan.parent_row[0] == strix::exec::kStepNoParent && plan.parent_row[1] == 0U &&
              plan.parent_row[2] == 1U && plan.parent_row[3] == 2U && plan.parent_row[4] == 3U &&
              plan.parent_row[5] == 2U && plan.parent_row[6] == 5U && plan.parent_row[7] == 6U &&
              plan.parent_row[8] == strix::exec::kStepNoParent,
          "micro-tree parent_row forks at pivot_step and uses the exec no-parent value");
    check(opt.cost_model().bucket_for_rows(plan.total_rows) == opt.cost_model().bucket_for_rows(plan.main_rows),
          "the branch stays in the bucket that prices the main chain");

    // Only 1 free row (w = 7 -> bucket 8): inactive.
    const auto tight = opt.plan_solo_micro_tree(cand, 6U);
    check(!tight.active && tight.free_rows == 1U && tight.branch_rows == 0U && tight.total_rows == 7U,
          "micro-tree stays inactive when fewer than 2 free rows remain");

    // Bucket full (w = 8): inactive.
    const auto full = opt.plan_solo_micro_tree(cand, 7U);
    check(!full.active && full.free_rows == 0U && full.total_rows == 8U, "micro-tree stays inactive on a full bucket");

    LaneDraftCandidates long_cand = cand;
    long_cand.count = 15U;
    for (std::uint32_t j = 8U; j < 15U; ++j) {
        long_cand.p1[j] = 0.90F;
        long_cand.p2[j] = 0.04F;
    }
    // w = 10 prices at bucket 12, not at a 16-row tile: 2 free rows, and the 12-row total stays in
    // bucket 12. (Padding to 16 would add rows the cost table charges for.)
    const auto b12 = opt.plan_solo_micro_tree(long_cand, 9U);
    check(b12.active && b12.priced_rows == 12U && b12.free_rows == 2U && b12.branch_rows == 2U &&
              b12.total_rows == 12U && opt.cost_model().bucket_for_rows(b12.total_rows) == 12U,
          "w=10 branches inside bucket 12 and never crosses into bucket 16");
    // w = 13 -> bucket 16, free = 3: active.
    const auto b16 = opt.plan_solo_micro_tree(long_cand, 12U);
    check(b16.active && b16.priced_rows == 16U && b16.free_rows == 3U && b16.branch_rows == 3U &&
              b16.total_rows == 16U && b16.pivot_step == 2U && b16.parent_row[13] == 2U &&
              b16.parent_row[14] == 13U && b16.parent_row[15] == 14U,
          "micro-tree activates inside the 16-row bucket");
    // For every depth the plan stays inside the priced bucket and inside max_total_rows.
    for (std::uint32_t d = 0U; d <= 15U; ++d) {
        const auto p = opt.plan_solo_micro_tree(long_cand, d);
        check(p.total_rows <= 16U && p.total_rows <= p.priced_rows &&
                  opt.cost_model().bucket_for_rows(p.total_rows) == opt.cost_model().bucket_for_rows(p.main_rows),
              "branch rows are always rows the cost table already charges");
    }

    // Ineligible confidences: inactive even with free rows. NaN rows are never a pivot.
    LaneDraftCandidates no_pivot;
    no_pivot.count = 4U;
    no_pivot.p1 = {0.95F, 0.92F, 0.30F, 0.25F};
    no_pivot.p2 = {0.02F, 0.03F, 0.25F, 0.20F};  // steps 0,1: margin >= 1.4; steps 2,3: mass <= 0.65
    const auto none = opt.plan_solo_micro_tree(no_pivot, 4U);
    check(!none.active && none.free_rows == 3U && none.branch_rows == 0U,
          "micro-tree stays inactive when no pivot meets the thresholds");
    no_pivot.p1[2] = std::numeric_limits<float>::quiet_NaN();
    check(!opt.plan_solo_micro_tree(no_pivot, 4U).active, "NaN row is not a pivot");
}

void test_burst_hysteresis_gears() {
    using namespace strix::spec;

    AsymmetricBurstController ctrl(burst_config(6U, 5U));
    check(ctrl.gear() == BurstGear::b8 && ctrl.block_size() == 8U && ctrl.max_drafts() == 7U,
          "burst controller starts in B=8 gear");

    // r_prev = 5 stays in B8; r_prev = 6 promotes B8 -> B16.
    check(ctrl.observe_round(5U) == BurstGear::b8, "r_prev=5 does not promote B8");
    check(ctrl.observe_round(6U) == BurstGear::b16, "r_prev=6 promotes B8 -> B16");
    check(ctrl.block_size() == 16U && ctrl.max_drafts() == 15U, "B16 exposes 15 max drafts");

    // Hold in B16 at the promoting value and one below it; demote under the hold threshold.
    check(ctrl.observe_round(6U) == BurstGear::b16, "r_prev=6 (the promoting value) holds B16");
    check(ctrl.observe_round(5U) == BurstGear::b16, "r_prev=5 holds B16 (hold threshold below promote)");
    check(ctrl.observe_round(11U) == BurstGear::b16, "r_prev=11 holds B16");
    check(ctrl.observe_round(4U) == BurstGear::b8, "r_prev=4 demotes B16 -> B8");
    check(ctrl.observe_round(5U) == BurstGear::b8, "r_prev=5 does not re-promote from B8");

    // Sustained short rounds drive EMA(acc) < 1.8 -> B4.
    ctrl.reset();
    for (int i = 0; i < 6; ++i) (void)ctrl.observe_round(1U);
    check(ctrl.ema_accepted() < 1.8 && ctrl.gear() == BurstGear::b4 && ctrl.block_size() == 4U,
          "sustained short rounds enter the B4 gear");

    // In B4: r_prev = 2 stays in B4; r_prev = 3 recovers to B8 without immediate ping-pong.
    check(ctrl.observe_round(2U) == BurstGear::b4, "r_prev=2 stays in B4");
    check(ctrl.observe_round(3U) == BurstGear::b8, "r_prev=3 recovers B4 -> B8");
    check(ctrl.observe_round(3U) == BurstGear::b8, "steady r_prev=3 stays in B8");

    (void)ctrl.observe_round(1U);
    check(ctrl.observe_round(1U) == BurstGear::b4 && ctrl.ema_accepted() < 1.8,
          "a new run of short rounds re-enters B4");
}

// The defect this test exists for: promote at r_prev >= 6 with hold at r_prev >= 7 made a steady
// r_prev == 6 alternate B8, B16, B8, B16 every round.
void test_burst_hysteresis_never_oscillates_on_steady_input() {
    using namespace strix::spec;

    // The inverted pair is rejected outright, as is any hold above promote.
    expect_throws([] { (void)AsymmetricBurstController(burst_config(6U, 7U)); },
                  "hold threshold above promote threshold rejected");
    expect_throws([] { (void)AsymmetricBurstController(burst_config(5U, 6U)); }, "inverted thresholds rejected");
    expect_throws([] { (void)AsymmetricBurstController(burst_config(6U, 2U)); }, "hold below B4 recovery rejected");

    // Steady r_prev == 6 for the admitted threshold pairs: at most one promotion, then no change.
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> pairs{{{6U, 5U}, {7U, 5U}, {6U, 6U}}};
    for (const auto& [promote, hold] : pairs) {
        AsymmetricBurstController ctrl(burst_config(promote, hold));
        BurstGear prev = ctrl.gear();
        std::uint32_t changes = 0U;
        for (int round = 0; round < 1000; ++round) {
            const BurstGear now = ctrl.observe_round(6U);
            if (now != prev) ++changes;
            prev = now;
        }
        const BurstGear settled = promote <= 6U ? BurstGear::b16 : BurstGear::b8;
        check(ctrl.gear() == settled, "steady r_prev=6 settles on one gear");
        check(changes == (settled == BurstGear::b16 ? 1U : 0U), "steady r_prev=6: zero oscillation");
    }
    // Promote >= 7 / hold >= 5, entered in B16: steady 6 holds B16 for good.
    {
        AsymmetricBurstController ctrl(burst_config(7U, 5U));
        ctrl.reset(BurstGear::b16);
        bool held = true;
        for (int round = 0; round < 1000; ++round) held = held && ctrl.observe_round(6U) == BurstGear::b16;
        check(held, "steady r_prev=6 holds B16 under promote 7 / hold 5");
    }

    // Every steady r_prev in 1..16, from every starting gear, every admitted (promote, hold) pair:
    // after a settling prefix the gear never changes again.
    for (std::uint32_t promote = 3U; promote <= 16U; ++promote) {
        for (std::uint32_t hold = 3U; hold <= promote; ++hold) {
            for (const BurstGear start : {BurstGear::b4, BurstGear::b8, BurstGear::b16}) {
                for (std::uint32_t r = 1U; r <= 16U; ++r) {
                    AsymmetricBurstController ctrl(burst_config(promote, hold));
                    ctrl.reset(start);
                    for (int round = 0; round < 64; ++round) (void)ctrl.observe_round(r);
                    const BurstGear settled = ctrl.gear();
                    bool stable = true;
                    for (int round = 0; round < 256; ++round) stable = stable && ctrl.observe_round(r) == settled;
                    check(stable, "steady r_prev settles on one gear for every admitted threshold pair");
                    if (!stable) return;
                }
            }
        }
    }

    // Alternating 5, 6, 5, 6 around the promote threshold: the hysteresis absorbs it (one promotion).
    AsymmetricBurstController ctrl(burst_config(6U, 5U));
    std::uint32_t changes = 0U;
    BurstGear prev = ctrl.gear();
    for (int round = 0; round < 200; ++round) {
        const BurstGear now = ctrl.observe_round(round % 2 == 0 ? 5U : 6U);
        if (now != prev) ++changes;
        prev = now;
    }
    check(changes == 1U && ctrl.gear() == BurstGear::b16, "jitter of one around the threshold changes gear once");
}

}  // namespace

int main() {
    test_survival_is_the_mtp_schedule();
    test_unset_configs_are_rejected();
    test_online_ema_piecewise_cost_model();
    test_unmeasured_cells_follow_the_measured_scale();
    test_solo_width();
    test_cohort_width();
    test_solo_micro_tree_trigger();
    test_burst_hysteresis_gears();
    test_burst_hysteresis_never_oscillates_on_steady_input();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("verify width optimizer: PASS");
    return EXIT_SUCCESS;
}
