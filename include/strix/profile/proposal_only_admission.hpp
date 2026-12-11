#pragma once
// Proposal-only drafter levers: the shared admission rule.
//
// A drafter proposes tokens and the target verifies every one of them, so the arithmetic of the drafter can decide
// how many drafts are accepted but not which tokens are emitted. A lever that changes only that arithmetic (its
// attention form, its head, its weight coding, its draft vocabulary) is "proposal-only" when three invariants hold:
//
//   1. Width-invariant target. A verified row has the same bits whatever the accepted-prefix length and the cohort
//      it was launched in. The EXACT tier guarantees it. FAST / TURBO lose it as soon as the target runs a form
//      whose row result depends on the row count (a cohort-size dependent head) or on where the commits fall (a
//      recurrent state narrowed once per window).
//   2. Reported q is the sampled q. Rejection sampling reads q(d): it accepts when u q(d) < p(d) and otherwise
//      samples normalize(max(0, p - q)). The output distribution is exactly p only when the q handed to the verifier
//      is the distribution the draft was drawn from (zero outside the draft vocabulary). Greedy and coupled
//      verification never read q.
//   3. Isolated drafter state. The lever writes only state the target never reads (the drafter's own ring, K/V and
//      scratch), and reads nothing the target's result depends on having been written by the drafter.
//
// Class of a lever under one verification rule (classify):
//   greedy, coupled : invariants 1 and 3 -> EXACT. Emitted ids, target logits and state digests equal lever-off.
//   rejection       : invariants 1, 2 and 3 -> FAST. The distribution is exactly p; the tokens of one seed depend on
//                     which rows carried accepted drafts, so it is not a bitwise class.
//   invariant 1 or 3 missing -> the lever is not proposal-only on this route: its own (incumbent) tier rule and its
//                     own quality gate decide, as before this rule existed.
//   rejection with invariants 1 and 3 but not 2 -> refused: no tier admits a verifier that is handed a false q.
//
// The class is what a lever may claim, not what runs. resolve() applies the evidence: without receipts a lever stays
// off unless it is asked for by name, and an explicit request outside its class is refused by name. Receipts:
//   identity  ids, target logits and state digests equal lever-off under --profile exact (greedy or coupled) at every
//             width of kIdentityWidths, on the tree being merged;
//   fast gate the free-running gate arm with drafting on inside the FAST class bars (rejection only; there is no
//             lever-specific KL gate, because the gate scores target logits the drafter never touches);
//   gain      tokens per pass and tok/s against lever-off in the enabled regime (a lossy drafter can win a pass and
//             lose it back in acceptance).
//
// Nothing binds this header yet: the drafter levers keep their incumbent tier rules until their receipts exist.
#include "strix/engine_profile.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::profile::proposal_only {

// How the target decides a drafted row (strix/token_sampling.hpp: greedy is temperature 0; SampledAcceptance).
enum class Verification : std::uint8_t { greedy, coupled, rejection };

// What the lever's path hands to a rejection verifier as q.
//   unproven  nothing is established (the default: never admitted under rejection)
//   sampled   the distribution the draft was drawn from, in the same arithmetic, zero outside its support
//   point     a deterministic proposal, q(d) = 1 (TokenSampler::draft_point)
//   other     q comes from another arithmetic than the draw (for example a float head's q for a draft drawn from a
//             coded head): unsound
enum class QReport : std::uint8_t { unproven, sampled, point, other };

// Target forms that break invariant 1. Every member false is a width-invariant target.
struct TargetForms {
    bool cohort_dependent_rows = false;      // a row's result depends on the number of rows launched with it
    bool commit_dependent_state = false;     // stored state depends on the accepted-prefix lengths
    [[nodiscard]] constexpr bool width_invariant() const noexcept {
        return !cohort_dependent_rows && !commit_dependent_state;
    }
};

// Invariant 1 for a tier: EXACT is width-invariant by definition (every admitted lever is bit-exact against the
// serial reference); the other tiers are width-invariant only when no active form says otherwise.
[[nodiscard]] constexpr bool target_width_invariant(Name tier, TargetForms active) noexcept {
    return tier == Name::standard || active.width_invariant();
}

// The three statements a binding makes about one lever on one route. The defaults admit nothing.
struct Facts {
    bool target_width_invariant = false;  // invariant 1 (target_width_invariant(tier, forms))
    QReport q = QReport::unproven;        // invariant 2
    bool drafter_state_isolated = false;  // invariant 3
};

enum class Class : std::uint8_t {
    exact,      // admissible in every tier: emitted ids equal lever-off
    fast,       // admissible in FAST and TURBO: exact in distribution
    incumbent,  // not proposal-only here: the lever's own tier rule and gate apply
    refused,    // unsound under this verification: no tier admits it
};

enum class Reason : std::uint8_t {
    proposal_only,           // every invariant the verification needs holds
    target_width_dependent,  // invariant 1 fails
    drafter_state_shared,    // invariant 3 fails
    q_not_sampled,           // invariant 2 fails: q is unproven or comes from another arithmetic
};

struct Decision {
    Class cls = Class::incumbent;
    Reason reason = Reason::target_width_dependent;
    [[nodiscard]] constexpr bool operator==(const Decision&) const noexcept = default;
};

[[nodiscard]] constexpr bool q_is_sampled(QReport q) noexcept { return q == QReport::sampled || q == QReport::point; }

[[nodiscard]] constexpr Decision classify(const Facts& facts, Verification verification) noexcept {
    if (!facts.drafter_state_isolated) return {Class::incumbent, Reason::drafter_state_shared};
    if (!facts.target_width_invariant) return {Class::incumbent, Reason::target_width_dependent};
    if (verification != Verification::rejection) return {Class::exact, Reason::proposal_only};
    if (!q_is_sampled(facts.q)) return {Class::refused, Reason::q_not_sampled};
    return {Class::fast, Reason::proposal_only};
}

// True when a lever of this class may run in the tier under the proposal rule. `incumbent` and `refused` are never
// admitted here. `quality` is a base tier plus depth and resolves through its base tier, not through this rule.
[[nodiscard]] constexpr bool admits(Class cls, Name tier) noexcept {
    switch (cls) {
        case Class::exact: return tier == Name::standard || tier == Name::fast || tier == Name::turbo;
        case Class::fast: return tier == Name::fast || tier == Name::turbo;
        case Class::incumbent:
        case Class::refused: break;
    }
    return false;
}

// Cohort widths of the identity receipt.
inline constexpr std::array<unsigned, 3> kIdentityWidths{1U, 4U, 8U};

struct Receipts {
    std::array<bool, kIdentityWidths.size()> identity{};  // one per kIdentityWidths entry, under --profile exact
    bool fast_gate = false;                               // free-running FAST gate arm with drafting on
    bool gain = false;                                    // tokens per pass and tok/s against lever-off
    [[nodiscard]] constexpr bool identity_complete() const noexcept {
        for (const bool width : identity)
            if (!width) return false;
        return true;
    }
};

// The qualification the class asks for (without the gain receipt).
[[nodiscard]] constexpr bool qualified(Class cls, const Receipts& receipts) noexcept {
    switch (cls) {
        case Class::exact: return receipts.identity_complete();
        case Class::fast: return receipts.identity_complete() && receipts.fast_gate;
        case Class::incumbent:
        case Class::refused: break;
    }
    return false;
}

enum class State : std::uint8_t {
    off,          // not running under this rule (the incumbent rule may still run it)
    on_default,   // qualified, with a gain receipt: on in this tier
    on_explicit,  // asked for by name and qualified, no gain receipt yet
    on_pending,   // asked for by name ahead of its receipts: runs unqualified, stamped so
};

struct Resolution {
    State state = State::off;
    Decision decision;
    bool defer_to_incumbent = false;  // the lever is not proposal-only here: apply its own tier rule
    [[nodiscard]] constexpr bool on() const noexcept { return state != State::off; }
    [[nodiscard]] constexpr bool qualified() const noexcept {
        return state == State::on_default || state == State::on_explicit;
    }
};

struct Request {
    Name tier = Name::standard;
    Verification verification = Verification::greedy;
    bool asked = false;          // the lever's switch is set to its on value
    bool allow_pending = false;  // an unqualified explicit request may run (benchmarks, receipts in progress)
};

[[nodiscard]] constexpr std::string_view word(Verification verification) noexcept {
    switch (verification) {
        case Verification::greedy: return "greedy";
        case Verification::coupled: return "coupled";
        case Verification::rejection: break;
    }
    return "rejection";
}

[[nodiscard]] constexpr std::string_view word(Reason reason) noexcept {
    switch (reason) {
        case Reason::proposal_only: return "proposal-only";
        case Reason::target_width_dependent: return "the target's rows depend on the verified width";
        case Reason::drafter_state_shared: return "the drafter state is not isolated from the target";
        case Reason::q_not_sampled: break;
    }
    return "the reported q is not the distribution the draft was drawn from";
}

// Resolves one lever. Throws std::invalid_argument, naming `lever`, for an explicit request that no tier can admit
// under this verification (a false q) or that this tier does not admit (a FAST-class lever under EXACT). Without an
// explicit request nothing is ever refused: the lever is off until it is qualified and has a gain receipt.
[[nodiscard]] inline Resolution resolve(std::string_view lever, const Facts& facts, const Receipts& receipts,
                                        const Request& request) {
    Resolution out;
    out.decision = classify(facts, request.verification);
    if (out.decision.cls == Class::incumbent) {
        out.defer_to_incumbent = true;
        return out;
    }
    const auto refuse = [&](std::string_view why) {
        return std::invalid_argument(std::string(lever) + ": " + std::string(why));
    };
    if (out.decision.cls == Class::refused) {
        if (request.asked)
            throw refuse(std::string(word(out.decision.reason)) + "; " + std::string(word(request.verification)) +
                         " verification would not sample the target distribution");
        return out;
    }
    if (request.tier == Name::quality) {
        if (request.asked) throw refuse("--profile quality resolves drafter levers through its base tier");
        return out;
    }
    if (!admits(out.decision.cls, request.tier)) {
        if (request.asked)
            throw refuse("under " + std::string(word(request.verification)) +
                         " verification this lever is exact in distribution, not bitwise; it requires the FAST or "
                         "TURBO profile");
        return out;
    }
    const bool passed = qualified(out.decision.cls, receipts);
    if (passed && receipts.gain) out.state = State::on_default;
    else if (passed && request.asked) out.state = State::on_explicit;
    else if (request.asked && request.allow_pending) out.state = State::on_pending;
    else if (request.asked)
        throw refuse("its identity receipt (lever on equals lever off at C1, C4 and C8 under --profile exact) has "
                     "not passed; ask for it with the pending allowance to run it unqualified");
    return out;
}

}  // namespace strix::profile::proposal_only
