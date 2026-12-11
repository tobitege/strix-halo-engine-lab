// Proposal-only drafter admission (strix/profile/proposal_only_admission.hpp), CPU.
//   1. The class table: every combination of the three invariants and the three verification rules.
//   2. resolve(): default off without receipts, on with them, and the named refusals.
//   3. A host oracle of why the table is right. A deterministic toy target is decoded with drafters of different
//      arithmetic and depth through the shared decision rules (strix/token_sampling.hpp):
//        greedy / coupled, invariants 1 and 3 hold  -> the emitted ids equal plain decode for every drafter;
//        invariant 1 broken (rows depend on the width) -> some drafter changes the ids;
//        invariant 3 broken (the target reads drafter state) -> some drafter changes the ids;
//        rejection with the sampled q                -> ids differ per drafter, the distribution is exactly p;
//        rejection with a q from another arithmetic  -> the distribution is not p.
#include "strix/profile/proposal_only_admission.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace po = strix::profile::proposal_only;
using strix::profile::Name;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0, unsigned b = 0) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::fprintf(stderr, "FAIL: %s (%u, %u)\n", what, a, b);
}

// ---- 1. class table ----

static_assert(po::classify({}, po::Verification::greedy).cls == po::Class::incumbent, "the defaults admit nothing");
static_assert(po::classify({.target_width_invariant = true, .q = po::QReport::unproven, .drafter_state_isolated = true},
                           po::Verification::greedy) == po::Decision{po::Class::exact, po::Reason::proposal_only});
static_assert(po::classify({.target_width_invariant = true, .q = po::QReport::other, .drafter_state_isolated = true},
                           po::Verification::coupled).cls == po::Class::exact, "coupled never reads q");
static_assert(po::classify({.target_width_invariant = true, .q = po::QReport::sampled, .drafter_state_isolated = true},
                           po::Verification::rejection) == po::Decision{po::Class::fast, po::Reason::proposal_only});
static_assert(po::classify({.target_width_invariant = true, .q = po::QReport::other, .drafter_state_isolated = true},
                           po::Verification::rejection) == po::Decision{po::Class::refused, po::Reason::q_not_sampled});
static_assert(po::target_width_invariant(Name::standard, {.cohort_dependent_rows = true, .commit_dependent_state = true}));
static_assert(!po::target_width_invariant(Name::fast, {.cohort_dependent_rows = true, .commit_dependent_state = false}));
static_assert(!po::target_width_invariant(Name::turbo, {.cohort_dependent_rows = false, .commit_dependent_state = true}));
static_assert(po::target_width_invariant(Name::fast, {}));

void class_table_tests() {
    constexpr std::array verifications{po::Verification::greedy, po::Verification::coupled, po::Verification::rejection};
    constexpr std::array reports{po::QReport::unproven, po::QReport::sampled, po::QReport::point, po::QReport::other};
    unsigned exact = 0, fast = 0, incumbent = 0, refused = 0;
    for (const bool width : {false, true})
        for (const bool isolated : {false, true})
            for (const auto q : reports)
                for (const auto verification : verifications) {
                    const po::Facts facts{width, q, isolated};
                    const auto got = po::classify(facts, verification);
                    po::Class want = po::Class::incumbent;
                    if (width && isolated) {
                        if (verification != po::Verification::rejection) want = po::Class::exact;
                        else want = po::q_is_sampled(q) ? po::Class::fast : po::Class::refused;
                    }
                    expect(got.cls == want, "class table", static_cast<unsigned>(q), static_cast<unsigned>(verification));
                    expect((got.reason == po::Reason::proposal_only) ==
                               (got.cls == po::Class::exact || got.cls == po::Class::fast),
                           "the reason is proposal-only exactly for the admitted classes");
                    if (!isolated) expect(got.reason == po::Reason::drafter_state_shared, "shared state is named first");
                    exact += got.cls == po::Class::exact;
                    fast += got.cls == po::Class::fast;
                    incumbent += got.cls == po::Class::incumbent;
                    refused += got.cls == po::Class::refused;
                }
    expect(exact == 8U && fast == 2U && refused == 2U && incumbent == 36U, "class counts", exact, incumbent);

    constexpr std::array tiers{Name::standard, Name::fast, Name::quality, Name::turbo};
    for (const auto tier : tiers) {
        expect(po::admits(po::Class::exact, tier) == (tier != Name::quality), "EXACT class: every speed tier");
        expect(po::admits(po::Class::fast, tier) == (tier == Name::fast || tier == Name::turbo),
               "FAST class: FAST and TURBO only");
        expect(!po::admits(po::Class::incumbent, tier) && !po::admits(po::Class::refused, tier),
               "incumbent and refused are never admitted by this rule");
    }
    // Tiers are nested: whatever EXACT admits FAST admits, whatever FAST admits TURBO admits.
    for (const auto cls : {po::Class::exact, po::Class::fast, po::Class::incumbent, po::Class::refused}) {
        expect(!po::admits(cls, Name::standard) || po::admits(cls, Name::fast), "FAST contains EXACT");
        expect(!po::admits(cls, Name::fast) || po::admits(cls, Name::turbo), "TURBO contains FAST");
    }
}

// ---- 2. resolve ----

template <class Call>
bool refuses(Call&& call, const char* needle) {
    try {
        (void)call();
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).find(needle) != std::string::npos;
    }
    return false;
}

void resolve_tests() {
    const po::Facts proposal{.target_width_invariant = true, .q = po::QReport::sampled, .drafter_state_isolated = true};
    const po::Receipts none{};
    const po::Receipts identity{.identity = {true, true, true}, .fast_gate = false, .gain = false};
    const po::Receipts partial{.identity = {true, true, false}, .fast_gate = true, .gain = true};
    const po::Receipts exact_all{.identity = {true, true, true}, .fast_gate = false, .gain = true};
    const po::Receipts fast_all{.identity = {true, true, true}, .fast_gate = true, .gain = true};
    constexpr std::array tiers{Name::standard, Name::fast, Name::turbo};
    constexpr std::array verifications{po::Verification::greedy, po::Verification::coupled, po::Verification::rejection};

    // No receipt, no request: off in every tier and under every verification, and nothing throws.
    for (const auto tier : {Name::standard, Name::fast, Name::quality, Name::turbo})
        for (const auto verification : verifications)
            for (const auto q : {po::QReport::unproven, po::QReport::sampled, po::QReport::other})
                for (const bool width : {false, true})
                    for (const bool isolated : {false, true}) {
                        const auto r = po::resolve("draft.x", {width, q, isolated}, none,
                                                   {.tier = tier, .verification = verification});
                        expect(!r.on(), "default behaviour is unchanged without receipts");
                        expect(r.defer_to_incumbent == !(width && isolated), "non-proposal levers keep their own rule");
                    }

    for (const auto tier : tiers)
        for (const auto verification : {po::Verification::greedy, po::Verification::coupled}) {
            const po::Request quiet{.tier = tier, .verification = verification};
            const po::Request asked{.tier = tier, .verification = verification, .asked = true};
            const po::Request pending{.tier = tier, .verification = verification, .asked = true, .allow_pending = true};
            expect(po::resolve("draft.x", proposal, exact_all, quiet).state == po::State::on_default,
                   "identity + gain: on by default in every tier", static_cast<unsigned>(tier));
            expect(po::resolve("draft.x", proposal, identity, quiet).state == po::State::off,
                   "identity without a gain receipt stays opt-in");
            expect(po::resolve("draft.x", proposal, identity, asked).state == po::State::on_explicit,
                   "identity without gain: explicit and qualified");
            expect(po::resolve("draft.x", proposal, partial, quiet).state == po::State::off,
                   "an identity receipt missing one width does not qualify");
            expect(po::resolve("draft.x", proposal, none, pending).state == po::State::on_pending &&
                       !po::resolve("draft.x", proposal, none, pending).qualified(),
                   "pending allowance: runs unqualified");
            expect(refuses([&] { return po::resolve("draft.x", proposal, partial, asked); }, "draft.x: its identity receipt"),
                   "an explicit request ahead of the identity receipt is refused by name");
        }

    // Rejection: FAST class.
    const po::Request rejection_exact{.tier = Name::standard, .verification = po::Verification::rejection};
    expect(!po::resolve("draft.x", proposal, fast_all, rejection_exact).on(), "rejection is never on under EXACT");
    expect(refuses([&] {
               auto asked = rejection_exact;
               asked.asked = true;
               return po::resolve("draft.x", proposal, fast_all, asked);
           }, "requires the FAST or TURBO profile"),
           "an explicit rejection-verified lever under EXACT is refused");
    for (const auto tier : {Name::fast, Name::turbo}) {
        const po::Request quiet{.tier = tier, .verification = po::Verification::rejection};
        expect(po::resolve("draft.x", proposal, fast_all, quiet).state == po::State::on_default, "FAST class on by default");
        expect(!po::resolve("draft.x", proposal, exact_all, quiet).on(), "rejection also needs the FAST gate arm");
        auto asked = quiet;
        asked.asked = true;
        auto unsound = proposal;
        unsound.q = po::QReport::other;
        expect(!po::resolve("draft.x", unsound, fast_all, quiet).on(), "a false q is never on");
        expect(refuses([&] { return po::resolve("draft.x", unsound, fast_all, asked); }, "reported q is not the distribution"),
               "an explicit false q is refused in every tier");
        auto pending = asked;
        pending.allow_pending = true;
        expect(refuses([&] { return po::resolve("draft.x", unsound, none, pending); }, "reported q is not the distribution"),
               "the pending allowance does not admit a false q");
    }
    expect(refuses([&] {
               return po::resolve("draft.x", proposal, exact_all,
                                  {.tier = Name::quality, .verification = po::Verification::greedy, .asked = true});
           }, "base tier"),
           "quality resolves through its base tier");
    // A lever that is not proposal-only is never decided here, even when asked for: the incumbent rule answers.
    const auto deferred = po::resolve("draft.x", {.target_width_invariant = false, .q = po::QReport::sampled,
                                                  .drafter_state_isolated = true}, fast_all,
                                      {.tier = Name::fast, .verification = po::Verification::greedy, .asked = true});
    expect(!deferred.on() && deferred.defer_to_incumbent &&
               deferred.decision.reason == po::Reason::target_width_dependent, "width-dependent target defers");
}

// ---- 3. oracle ----

constexpr unsigned kVocab = 12U;

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33U;
    return x;
}
double unit(std::uint64_t x) { return static_cast<double>(mix(x) >> 11U) * 0x1p-53; }

using Logits = std::array<float, kVocab>;

struct Target {
    bool width_dependent = false;  // breaks invariant 1: a row's logits depend on the rows launched with it
    bool reads_shared = false;     // breaks invariant 3: the row reads a cell the drafter may write
    [[nodiscard]] Logits logits(std::uint64_t context, unsigned width, std::uint32_t shared) const {
        Logits out{};
        for (unsigned t = 0; t < kVocab; ++t) {
            double value = 6.0 * unit(context * 131U + t);
            if (width_dependent) value += 2.5 * unit(context * 977U + t * 31U + width);
            if (reads_shared) value += 2.5 * unit(context * 613U + t * 17U + shared);
            out[t] = static_cast<float>(value);
        }
        return out;
    }
};

std::uint32_t argmax(const Logits& logits) {
    std::uint32_t best = 0;
    for (std::uint32_t t = 1; t < kVocab; ++t)
        if (logits[t] > logits[best]) best = t;
    return best;
}

strix::TokenDistribution distribution(const Logits& logits) {
    std::array<std::uint32_t, kVocab> ids{};
    std::array<double, kVocab> p{};
    double sum = 0.0;
    for (unsigned t = 0; t < kVocab; ++t) {
        ids[t] = t;
        p[t] = std::exp(static_cast<double>(logits[t]));
        sum += p[t];
    }
    for (auto& value : p) value /= sum;
    return strix::make_token_distribution_from_probabilities(ids, p);
}

// One drafter arithmetic. variant 0 is "lever off"; the others perturb the proposal logits (a coded head, another
// attention form), draft to another depth, and may scribble on the shared cell.
struct Drafter {
    unsigned variant = 0, depth = 0;
    bool writes_shared = false;
    [[nodiscard]] Logits logits(std::uint64_t context) const {
        Logits out = Target{}.logits(context, 1U, 0U);
        for (unsigned t = 0; t < kVocab; ++t)
            out[t] += static_cast<float>(1.5 * variant * (unit(context * 389U + t * 7U + variant) - 0.5));
        return out;
    }
};

struct Run {
    std::vector<std::uint32_t> ids;
    unsigned accepted = 0, drafted = 0;
};

Run decode(const Target& target, const Drafter& drafter, po::Verification verification, unsigned tokens) {
    Run run;
    std::uint64_t context = 0x5eedULL;
    std::uint32_t shared = 0;
    while (run.ids.size() < tokens) {
        // The drafter chains `depth` proposals on its own continuation.
        std::vector<strix::TokenDraft> drafts;
        std::uint64_t chain = context;
        for (unsigned d = 0; d < drafter.depth; ++d) {
            const std::uint64_t position = run.ids.size() + d;
            const auto q = drafter.logits(chain);
            strix::TokenDraft draft;
            draft.position = position;
            draft.distribution = distribution(q);
            if (verification == po::Verification::greedy) draft.token = argmax(q);
            else if (verification == po::Verification::coupled) draft.token = draft.distribution.sample(unit(position * 3U));
            else draft.token = draft.distribution.sample(unit(position * 3U + 0x9000000ULL + drafter.variant));
            chain = mix(chain ^ (draft.token + 1U));
            drafts.push_back(std::move(draft));
        }
        if (drafter.writes_shared) shared = drafter.variant * 7U + drafter.depth;
        const auto width = static_cast<unsigned>(drafts.size()) + 1U;
        for (unsigned row = 0; row < width && run.ids.size() < tokens; ++row) {
            const std::uint64_t position = run.ids.size();
            const auto logits = target.logits(context, width, shared);
            const auto* draft = row < drafts.size() ? &drafts[row] : nullptr;
            strix::TokenDecision decision;
            if (verification == po::Verification::greedy) {
                decision.token = argmax(logits);
                decision.drafted = draft != nullptr;
                decision.accepted = draft != nullptr && draft->token == decision.token;
            } else if (verification == po::Verification::coupled) {
                decision = strix::decide_token_coupled(distribution(logits), draft, unit(position * 3U));
            } else {
                decision = strix::decide_token(distribution(logits), draft, unit(position * 3U), unit(position * 3U + 1U),
                                               unit(position * 3U + 2U));
            }
            run.ids.push_back(decision.token);
            run.drafted += decision.drafted;
            run.accepted += decision.accepted;
            context = mix(context ^ (decision.token + 1U));
            if (!decision.accepted) break;
        }
    }
    return run;
}

std::vector<Drafter> drafters(bool writes_shared) {
    std::vector<Drafter> out;
    for (unsigned variant = 0; variant < 4U; ++variant)
        for (const unsigned depth : {1U, 3U, 7U}) out.push_back({variant, depth, writes_shared});
    return out;
}

void identity_oracle_tests() {
    constexpr unsigned kTokens = 600U;
    for (const auto verification : {po::Verification::greedy, po::Verification::coupled}) {
        const Target target{};
        const auto plain = decode(target, {}, verification, kTokens);
        expect(plain.drafted == 0U, "plain decode drafts nothing");
        const po::Facts facts{.target_width_invariant = po::target_width_invariant(Name::fast, {}),
                              .q = po::QReport::unproven, .drafter_state_isolated = true};
        expect(po::classify(facts, verification).cls == po::Class::exact, "oracle route is EXACT class");
        unsigned lowest = kTokens, highest = 0U;
        for (const auto& drafter : drafters(false)) {
            const auto run = decode(target, drafter, verification, kTokens);
            expect(run.ids == plain.ids, "emitted ids equal plain decode for every drafter arithmetic", drafter.variant,
                   drafter.depth);
            lowest = std::min(lowest, run.accepted);
            highest = std::max(highest, run.accepted);
        }
        // The levers are not no-ops: they move acceptance, which is why a gain receipt is still required.
        expect(highest > lowest && highest > 0U, "drafter arithmetic changes acceptance only", lowest, highest);
    }

    // Invariant 1 broken: the same drafters now change the ids, under both bitwise verifications.
    for (const auto verification : {po::Verification::greedy, po::Verification::coupled}) {
        const Target target{.width_dependent = true, .reads_shared = false};
        const po::Facts facts{
            .target_width_invariant = po::target_width_invariant(Name::fast, {.cohort_dependent_rows = true,
                                                                              .commit_dependent_state = false}),
            .q = po::QReport::sampled, .drafter_state_isolated = true};
        expect(po::classify(facts, verification) ==
                   po::Decision{po::Class::incumbent, po::Reason::target_width_dependent},
               "a width-dependent target is not a proposal-only route");
        // Under EXACT the same form cannot be active, so the tier restores the invariant.
        expect(po::target_width_invariant(Name::standard, {.cohort_dependent_rows = true, .commit_dependent_state = false}),
               "EXACT is width-invariant");
        const auto reference = decode(target, {0U, 1U, false}, verification, kTokens);
        unsigned changed = 0;
        for (const auto& drafter : drafters(false)) changed += decode(target, drafter, verification, kTokens).ids != reference.ids;
        expect(changed != 0U, "with a width-dependent target the drafter changes the emitted ids");
    }

    // Invariant 3 broken: the drafter writes a cell the target reads.
    {
        const Target target{.width_dependent = false, .reads_shared = true};
        expect(po::classify({.target_width_invariant = true, .q = po::QReport::sampled, .drafter_state_isolated = false},
                            po::Verification::greedy) == po::Decision{po::Class::incumbent, po::Reason::drafter_state_shared},
               "shared drafter state is not a proposal-only route");
        const auto reference = decode(target, {0U, 1U, true}, po::Verification::greedy, kTokens);
        unsigned changed = 0;
        for (const auto& drafter : drafters(true))
            changed += decode(target, drafter, po::Verification::greedy, kTokens).ids != reference.ids;
        expect(changed != 0U, "a drafter that writes target-visible state changes the emitted ids");
        // The same drafters with their writes kept to themselves are proposal-only again.
        const auto plain = decode(target, {}, po::Verification::greedy, kTokens);
        for (const auto& drafter : drafters(false))
            expect(decode(target, drafter, po::Verification::greedy, kTokens).ids == plain.ids, "isolated state restores identity");
    }

    // Rejection is not a bitwise class even when everything holds: the tokens of one seed depend on the drafts.
    {
        const Target target{};
        const auto reference = decode(target, {0U, 1U, false}, po::Verification::rejection, kTokens);
        unsigned changed = 0;
        for (const auto& drafter : drafters(false))
            changed += decode(target, drafter, po::Verification::rejection, kTokens).ids != reference.ids;
        expect(changed != 0U, "rejection: per-seed tokens depend on the drafter (FAST class, never EXACT)");
    }
}

// Output distribution of one rejection-verified row: the draft is drawn from `sampled`, the verifier is handed
// `reported`. Midpoint grids over the accept and residual uniforms (the two are independent draws).
std::vector<double> rejection_output(const strix::TokenDistribution& p, std::span<const double> sampled,
                                     std::span<const double> reported) {
    constexpr unsigned kGrid = 20000U;
    const auto count = static_cast<std::uint32_t>(sampled.size());
    std::vector<std::uint32_t> ids(count);
    for (std::uint32_t t = 0; t < count; ++t) ids[t] = t;
    std::vector<double> out(count, 0.0);
    for (std::uint32_t d = 0; d < count; ++d) {
        if (!(sampled[d] > 0.0)) continue;
        strix::TokenDraft draft;
        draft.token = d;
        draft.distribution = strix::make_token_distribution_from_probabilities(ids, reported);
        unsigned accepted = 0;
        for (unsigned i = 0; i < kGrid; ++i)
            accepted += strix::decide_token(p, &draft, 0.5, (i + 0.5) / kGrid, 0.5).accepted;
        const double accept = static_cast<double>(accepted) / kGrid;
        out[d] += sampled[d] * accept;
        if (accepted == kGrid) continue;
        std::vector<unsigned> residual(count, 0U);
        for (unsigned j = 0; j < kGrid; ++j) {
            const auto decision = strix::decide_token(p, &draft, 0.5, 1.0 - 0x1p-40, (j + 0.5) / kGrid);
            if (decision.residual) ++residual[decision.token];
        }
        for (std::uint32_t t = 0; t < count; ++t)
            out[t] += sampled[d] * (1.0 - accept) * static_cast<double>(residual[t]) / kGrid;
    }
    return out;
}

double max_gap(std::span<const double> a, std::span<const double> b) {
    double gap = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) gap = std::max(gap, std::fabs(a[i] - b[i]));
    return gap;
}

void rejection_distribution_tests() {
    constexpr unsigned kTokens = 6U;
    const std::array<std::uint32_t, kTokens> ids{0U, 1U, 2U, 3U, 4U, 5U};
    double worst_true = 0.0, best_false = 1.0, worst_point = 0.0;
    for (unsigned trial = 0; trial < 12U; ++trial) {
        std::array<double, kTokens> p{}, q{}, other{};
        double ps = 0.0, qs = 0.0, os = 0.0;
        for (unsigned t = 0; t < kTokens; ++t) {
            p[t] = 0.05 + unit(trial * 100U + t);
            // The drafter is confident (a peaked q); the unsound path reports a flat head's q for the same draw.
            q[t] = 0.02 + std::pow(unit(trial * 100U + 50U + t), 4.0) * 3.0;
            other[t] = 1.0;
            ps += p[t];
            qs += q[t];
            os += other[t];
        }
        for (unsigned t = 0; t < kTokens; ++t) {
            p[t] /= ps;
            q[t] /= qs;
            other[t] /= os;
        }
        const auto target = strix::make_token_distribution_from_probabilities(ids, p);
        worst_true = std::max(worst_true, max_gap(rejection_output(target, q, q), p));
        best_false = std::min(best_false, max_gap(rejection_output(target, q, other), p));
        // A draft vocabulary subset: q is zero outside it and the residual still covers the full target support.
        std::array<double, kTokens> subset = q;
        subset[1] = subset[4] = 0.0;
        const double mass = 1.0 - q[1] - q[4];
        for (auto& value : subset) value /= mass;
        worst_true = std::max(worst_true, max_gap(rejection_output(target, subset, subset), p));
        // A deterministic proposal reports q(d) = 1 (QReport::point).
        std::array<double, kTokens> point{};
        point[trial % kTokens] = 1.0;
        worst_point = std::max(worst_point, max_gap(rejection_output(target, point, point), p));
    }
    std::printf("rejection oracle: max |out - p| with the sampled q %.2e, point q %.2e; min with a q from another "
                "arithmetic %.3f\n", worst_true, worst_point, best_false);
    expect(worst_true < 1.0e-3, "invariant 2 holds: the output distribution is p");
    expect(worst_point < 1.0e-3, "a point proposal with q = 1 is exact in distribution");
    expect(best_false > 0.02, "invariant 2 broken: the output distribution is not p");
    expect(po::classify({.target_width_invariant = true, .q = po::QReport::sampled, .drafter_state_isolated = true},
                        po::Verification::rejection).cls == po::Class::fast &&
               po::classify({.target_width_invariant = true, .q = po::QReport::point, .drafter_state_isolated = true},
                            po::Verification::rejection).cls == po::Class::fast &&
               po::classify({.target_width_invariant = true, .q = po::QReport::other, .drafter_state_isolated = true},
                            po::Verification::rejection).cls == po::Class::refused,
           "the classes follow the oracle");
}

}  // namespace

int main() {
    class_table_tests();
    resolve_tests();
    identity_oracle_tests();
    rejection_distribution_tests();
    if (failures != 0) {
        std::fprintf(stderr, "proposal-only admission tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("proposal-only admission tests PASS\n");
    return 0;
}
