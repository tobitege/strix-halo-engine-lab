#include "strix/spec/mtp/mtp_confidence_depth.hpp"
#include "strix/spec/mtp/mtp_draft_cut.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

// The host chain's per-step decision (chain_after_step without a keep callback).
std::uint32_t host_depth(const std::vector<float>& p, std::uint32_t requested, const strix::spec::MtpConfidenceDepth& policy,
    float min_probability) {
    for (std::uint32_t k = 0; k < requested; ++k) {
        if (policy.enabled() && !policy.accepts(p[k])) return k;
        if (min_probability > 0.0F && k + 1U < requested && p[k] < min_probability) return k + 1U;
    }
    return requested;
}

// The device decision, applied step by step as the draft head publishes each probability.
std::uint32_t cut_depth(const std::vector<float>& p, std::uint32_t requested, const strix::spec::MtpDraftCut& cut) {
    for (std::uint32_t k = 0; k < requested; ++k)
        if (const auto c = cut.decide(k, p[k])) return c - 1U;
    return requested;
}

strix::spec::MtpConfidenceDepth policy_at(std::optional<double> threshold) {
    return strix::spec::MtpConfidenceDepth::resolve(strix::profile::Name::fast, threshold);
}

void check(const std::vector<float>& p, std::optional<double> threshold, float min_probability, const char* what) {
    const auto policy = policy_at(threshold);
    const auto requested = static_cast<std::uint32_t>(p.size());
    const auto cut = strix::spec::make_mtp_draft_cut(policy.enabled(), policy.threshold(), min_probability, requested);
    expect(cut_depth(p, requested, cut) == host_depth(p, requested, policy, min_probability), what);
}

}  // namespace

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Disarmed: no rule, never cuts.
    expect(!strix::spec::make_mtp_draft_cut(false, 0.0F, 0.0F, 4U).armed(), "no policy and no minimum is disarmed");
    expect(strix::spec::MtpDraftCut{}.decide(0U, 0.0F) == 0U, "a disarmed cut keeps drafting");
    expect(policy_at(0.25).threshold() == 0.25F && policy_at(std::nullopt).threshold() == 0.0F, "policy threshold accessor");

    // Policy: below drops the step, equality keeps it, NaN drops it (not >=).
    check({0.9F, 0.4F, 0.9F}, 0.5, 0.0F, "policy below drops the step");
    check({0.9F, 0.5F, 0.1F}, 0.5, 0.0F, "policy equality keeps the step");
    check({0.9F, nan, 0.9F}, 0.5, 0.0F, "policy NaN drops the step");
    check({0.1F}, 0.5, 0.0F, "policy cuts at step 0 (depth 0)");
    check({0.9F, 0.9F, 0.1F}, 0.5, 0.0F, "policy cuts the last requested step");
    // Minimum: keeps the step that crosses it, never on the last requested step, equality keeps drafting.
    check({0.9F, 0.2F, 0.9F, 0.9F}, std::nullopt, 0.3F, "minimum keeps the crossing step");
    check({0.9F, 0.9F, 0.2F}, std::nullopt, 0.3F, "minimum has no effect on the last step");
    check({0.3F, 0.3F, 0.3F}, std::nullopt, 0.3F, "minimum equality keeps drafting");
    check({0.9F, nan, 0.9F}, std::nullopt, 0.3F, "minimum NaN keeps drafting (not <)");
    // Both: the policy is checked first on the same step.
    check({0.9F, 0.1F, 0.9F}, 0.5, 0.3F, "policy before minimum on one step");
    check({0.9F, 0.4F, 0.9F}, 0.3, 0.5F, "minimum when the policy accepts");
    expect(strix::spec::make_mtp_draft_cut(true, 0.5F, 0.3F, 3U).decide(1U, 0.1F) == 2U, "policy cut stores depth 1 plus one");
    expect(strix::spec::make_mtp_draft_cut(true, 0.3F, 0.5F, 3U).decide(1U, 0.4F) == 3U, "minimum cut stores depth 2 plus one");

    // Randomised equivalence over thresholds, depths and probability grids that hit equality.
    std::mt19937 rng(0x51c7U);
    std::uniform_int_distribution<int> depth(1, 7), grid(0, 8);
    const double thresholds[] = {0.0, 0.125, 0.25, 0.5, 0.75, 1.0};
    for (int i = 0; i < 20000; ++i) {
        std::vector<float> p(static_cast<std::size_t>(depth(rng)));
        for (auto& v : p) v = grid(rng) == 8 ? nan : static_cast<float>(grid(rng)) / 8.0F;
        const auto pick = static_cast<std::size_t>(grid(rng)) % 7U;
        const std::optional<double> threshold = pick == 6U ? std::nullopt : std::optional<double>(thresholds[pick]);
        const float minimum = static_cast<float>(grid(rng) % 5) / 8.0F;
        check(p, threshold, minimum, "randomised device cut equals the host chain");
        if (failures) break;
    }
    // Host lookahead: the default is the chain depth (no wait inside any chain); explicit values clamp to 1..16.
    for (std::uint32_t requested = 1; requested <= 24; ++requested) {
        const auto ahead = strix::spec::mtp_device_cut_ahead(0, requested);
        expect(ahead == requested, "default lookahead is the chain depth");
        for (std::uint32_t launched = 1; launched <= requested; ++launched)
            expect(!strix::spec::mtp_device_cut_waits(ahead, launched, requested), "default lookahead never waits inside the chain");
    }
    expect(strix::spec::mtp_device_cut_ahead(-3, 7) == 7U, "negative lookahead is the default");
    expect(strix::spec::mtp_device_cut_ahead(1, 7) == 1U && strix::spec::mtp_device_cut_ahead(99, 7) == 16U, "explicit lookahead clamps to 1..16");
    expect(!strix::spec::mtp_device_cut_waits(1, 1, 8) && strix::spec::mtp_device_cut_waits(1, 2, 8) &&
        !strix::spec::mtp_device_cut_waits(1, 8, 8), "lookahead 1 waits from the third launch and never after the last");
    {
        using Schedule = strix::spec::MtpDraftSchedule;
        const float strong[] = {0.9F, 0.9F, 0.9F};
        const float weak[] = {0.1F};
        const float runner_up[] = {0.01F, 0.01F, 0.01F};
        Schedule plan;
        plan.kind = Schedule::Kind::min_p;
        plan.count = 2U;
        plan.serial = 1.0;
        plan.owners[0] = {2.0, 2U, false};
        plan.owners[1] = {2.5, 4U, false};
        expect(plan.keep(1U, strong, nullptr) && !plan.keep(1U, weak, nullptr),
            "min-p snapshot prices the next owner with the observed draft confidence");
        plan.owners[1].provisional = true;
        expect(plan.keep(1U, weak, nullptr), "min-p snapshot explores a provisionally priced owner");
        plan.kind = Schedule::Kind::priced_min_p;
        plan.serial = 0.0;
        plan.horizon = 3U;
        plan.owners[1].provisional = false;
        plan.draft = 0.2;
        expect(plan.keep(1U, strong, nullptr), "priced min-p buys profitable draft work");
        plan.draft = 5.0;
        expect(!plan.keep(1U, strong, nullptr), "priced min-p rejects an expensive continuation");
        plan.owners[1].provisional = true;
        expect(plan.keep(1U, strong, nullptr), "priced min-p explores an unresolved width");
        plan.horizon = 2U;
        expect(!plan.keep(1U, strong, nullptr), "priced min-p cannot explore beyond the available budget");
        plan.horizon = 7U;
        plan.owners[1] = {20.0, 4U, false};
        plan.owners[2] = {2.1, 8U, false};
        plan.count = 3U;
        plan.draft = 0.2;
        expect(plan.keep(1U, strong, nullptr), "priced min-p can bridge an expensive R4 to a viable R8");
        plan.count = 2U;
        plan.owners[1] = {2.5, 4U, true};
        plan.serial = 1.0;
        plan.kind = Schedule::Kind::survival;
        plan.horizon = 3U;
        plan.draft = 5.0;
        plan.rho = 1.0;
        expect(!plan.keep(1U, weak, runner_up), "survival snapshot cuts a loss-making extension");
        plan.explore = 1.0;
        expect(plan.keep(1U, weak, runner_up), "survival snapshot allows one exploration step");
    }
    if (failures) return EXIT_FAILURE;
    std::puts("mtp draft cut tests passed");
    return EXIT_SUCCESS;
}
