#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MTP_DRAFT_CUT_FN __host__ __device__ inline
#else
#define STRIX_MTP_DRAFT_CUT_FN inline
#endif

namespace strix::spec {

// Fixed-size snapshot of the verifier's cost model, uploaded once per draft
// chain. The selector consumes it before publishing the next step's halt word.
struct MtpDraftSchedule {
    enum class Kind : std::uint8_t { off, min_p, survival, priced_min_p };
    struct Owner {
        double cost = 0.0;
        std::uint32_t rows = 0;
        bool provisional = false;
    };
    static constexpr std::uint32_t max_depth = 7U;
    Kind kind = Kind::off;
    std::uint32_t count = 0, horizon = 0;
    Owner owners[max_depth]{};
    double accepted[10]{}, tested[10]{};
    double serial = 0.0, draft = 0.0, rho = 0.0, explore = 0.0;
    double bias = 0.1956;

    STRIX_MTP_DRAFT_CUT_FN static double clamp(double value, double lo, double hi) {
        return value < lo ? lo : value > hi ? hi : value;
    }
    STRIX_MTP_DRAFT_CUT_FN static double logit(double probability) {
        const auto p = clamp(probability, 1e-6, 1.0 - 1e-6);
        return ::log(p / (1.0 - p));
    }
    STRIX_MTP_DRAFT_CUT_FN static double sigmoid(double value) {
        return 1.0 / (1.0 + ::exp(-clamp(value, -30.0, 30.0)));
    }
    STRIX_MTP_DRAFT_CUT_FN static double margin(float p, float p2) {
        const auto value = ::log(clamp(p, 1e-6, 1.0) / clamp(p2, 1e-6, 1.0));
        return value < 12.0 ? value : 12.0;
    }
    STRIX_MTP_DRAFT_CUT_FN static double survival(double bias, std::uint32_t step, float p, float p2) {
        double z = bias;
        z += 1.0131 * logit(p);
        z += -0.4434 * margin(p, p2);
        z += step == 1U ? -0.3505 : 0.0;
        z += step >= 2U ? -0.7112 : 0.0;
        return sigmoid(z);
    }
    STRIX_MTP_DRAFT_CUT_FN static double future(std::uint32_t depth, float p) {
        return sigmoid(0.3911 + 0.1133 * logit(p) + (depth == 1U ? 0.1019 : 0.0) +
            (depth >= 2U ? -0.1015 : 0.0));
    }
    STRIX_MTP_DRAFT_CUT_FN double value(double tokens, double ms) const {
        return rho > 0.0 ? tokens - rho * ms : tokens / ms;
    }
    STRIX_MTP_DRAFT_CUT_FN double survival_value(const double* expected, std::uint32_t depth) const {
        const auto paid = draft * static_cast<double>(depth);
        double best = serial > 0.0 ? value(expected[depth], serial * expected[depth] + paid) : 0.0;
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto admitted = owners[i].rows - 1U;
            const auto result = value(expected[admitted < depth ? admitted : depth], owners[i].cost + paid);
            if (result > best || (i == 0U && serial <= 0.0)) best = result;
        }
        return best;
    }
    STRIX_MTP_DRAFT_CUT_FN double min_p_acceptance(float p) const {
        const auto bin = static_cast<std::uint32_t>((p > 0.0F ? p : 0.0F) * 10.0F);
        const auto b = bin < 10U ? bin : 9U;
        return (accepted[b] + 2.0 * p) / (tested[b] + 2.0);
    }
    STRIX_MTP_DRAFT_CUT_FN bool keep(std::uint32_t depth, const float* p, const float* p2) const {
        if (kind == Kind::off || depth == 0U || depth > max_depth) return true;
        double expected[max_depth + 1U];
        expected[0] = 1.0;
        double run = 1.0;
        for (std::uint32_t i = 0; i < depth; ++i) {
            run *= kind == Kind::survival ? survival(bias, i, p[i], p2[i]) : min_p_acceptance(p[i]);
            expected[i + 1U] = expected[i] + run;
        }
        if (kind == Kind::survival) {
            const auto now = survival_value(expected, depth);
            const auto next = future(depth, p[depth - 1U]);
            for (auto i = depth; i < horizon; ++i) {
                run *= next;
                expected[i + 1U] = expected[i] + run;
                if (survival_value(expected, i + 1U) > now) return true;
            }
            return depth == 1U && survival(bias, 0U, p[0], p2[0]) < explore;
        }
        if (kind == Kind::priced_min_p) {
            const double paid = draft * depth;
            double best = serial > 0.0 ? expected[depth] / (serial * expected[depth] + paid) : 0.0;
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto& owner = owners[i];
                const auto admitted = owner.rows - 1U;
                if (owner.cost > 0.0 && admitted <= depth) {
                    const auto rate = expected[admitted] / (owner.cost + paid);
                    if (rate > best) best = rate;
                }
            }
            const auto future_acceptance = min_p_acceptance(p[depth - 1U]);
            auto known_depth = depth;
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto& owner = owners[i];
                const auto admitted = owner.rows - 1U;
                if (admitted <= depth) continue;
                if (admitted > horizon) break;
                if (owner.cost <= 0.0 || owner.provisional) return true;
                while (known_depth < admitted) {
                    run *= future_acceptance;
                    expected[known_depth + 1U] = expected[known_depth] + run;
                    ++known_depth;
                }
                if (expected[admitted] / (owner.cost + draft * admitted) > best) return true;
            }
            return false;
        }
        double best = serial > 0.0 ? 1.0 / serial : 0.0;
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& owner = owners[i];
            const auto admitted = owner.rows - 1U;
            if (admitted > depth) {
                if (owner.cost <= 0.0 || owner.provisional) return true;
                const auto next = min_p_acceptance(p[depth - 1U]);
                for (auto j = depth; j < admitted; ++j) {
                    run *= next;
                    expected[j + 1U] = expected[j] + run;
                }
                return expected[admitted] / owner.cost > best;
            }
            if (owner.cost > 0.0) {
                const auto result = expected[admitted] / owner.cost;
                if (result > best) best = result;
            }
        }
        return false;
    }
};

// Draft-chain depth cut, decided where the step's draft probability is produced (the draft head's
// argmax finish) so that the chain needs no host wait per step. The decision is the host chain's,
// in the host chain's order:
//   1. confidence policy (--mtp-confidence, FAST/TURBO only): a step whose probability is not
//      >= `below` is dropped, the chain depth becomes `step`;
//   2. minimum probability: on a step before the last, a probability < `minimum` keeps the step and
//      ends the chain, the depth becomes `step + 1`.
// decide() returns 0 to keep drafting, otherwise the new chain depth plus one (0 stays free for "live").
// Proposal scheduling only: the target still decides every emitted token.
struct MtpDraftCut {
    static constexpr std::uint32_t policy = 1U;
    static constexpr std::uint32_t min_probability = 2U;
    static constexpr std::uint32_t schedule = 4U;

    float below = 0.0F;
    float minimum = 0.0F;
    std::uint32_t requested = 0;
    std::uint32_t flags = 0;

    [[nodiscard]] STRIX_MTP_DRAFT_CUT_FN bool armed() const { return flags != 0U; }
    [[nodiscard]] STRIX_MTP_DRAFT_CUT_FN std::uint32_t decide(std::uint32_t step, float probability) const {
        if ((flags & policy) != 0U && !(probability >= below)) return step + 1U;
        if ((flags & min_probability) != 0U && step + 1U < requested && probability < minimum) return step + 2U;
        return 0U;
    }
};

// policy_enabled/policy_threshold: MtpConfidenceDepth; min_probability <= 0 leaves that rule off.
[[nodiscard]] inline MtpDraftCut make_mtp_draft_cut(bool policy_enabled, float policy_threshold,
    float min_probability, std::uint32_t requested) {
    MtpDraftCut cut;
    cut.requested = requested;
    if (policy_enabled) {
        cut.below = policy_threshold;
        cut.flags |= MtpDraftCut::policy;
    }
    if (min_probability > 0.0F) {
        cut.minimum = min_probability;
        cut.flags |= MtpDraftCut::min_probability;
    }
    return cut;
}

// Host lookahead of a device-cut chain (STRIX_MTP_DEVICE_CUT_AHEAD): how many launched steps the host keeps
// past the last step it has checked. Every stage of a step after a cut exits at entry on the cut word, so the
// default (0) is the chain depth: the host launches the whole chain and reads the depth once at the end.
// 1..16 keeps a bounded lookahead (values above 16 clamp to 16).
inline constexpr std::uint32_t mtp_device_cut_ahead(long long setting, std::uint32_t depth) noexcept {
    return setting <= 0 ? depth : static_cast<std::uint32_t>(setting > 16 ? 16 : setting);
}
// With `launched` steps enqueued (0..launched-1) of a `requested`-step chain: true when the host must wait for
// step launched - 1 - ahead (or a cut) before launching the next one.
inline constexpr bool mtp_device_cut_waits(std::uint32_t ahead, std::uint32_t launched, std::uint32_t requested) noexcept {
    return launched < requested && launched > ahead;
}

}  // namespace strix::spec

#undef STRIX_MTP_DRAFT_CUT_FN
