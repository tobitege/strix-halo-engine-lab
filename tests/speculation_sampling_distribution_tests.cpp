#include "strix/spec/verify/speculation_rng.hpp"
#include "strix/spec/verify/speculation.hpp"
#include "strix/spec/verify/speculation_sampling.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"
#include "strix/token_sampling.hpp"
#include "strix/token_sampling_device.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::uint32_t sample_categorical(
    std::span<const double> probabilities,
    double uniform) {
    double cumulative = 0.0;
    for (std::size_t index = 0;
         index < probabilities.size();
         ++index) {
        cumulative += probabilities[index];
        if (uniform < cumulative) {
            return static_cast<std::uint32_t>(index);
        }
    }
    return static_cast<std::uint32_t>(
        probabilities.size() - 1U);
}

void check_resident_sparse_distribution() {
    using namespace strix;
    constexpr std::array<std::uint32_t, 3> ids{0U, 2U, 3U};
    constexpr std::array<double, 3> probabilities{0.8, 0.0, 0.2};
    constexpr std::array<std::uint32_t, 4> all_ids{0U, 1U, 2U, 3U};
    constexpr std::array<double, 4> target{0.1, 0.3, 0.0, 0.6};
    constexpr std::uint64_t position = 8231U;
    constexpr std::uint64_t samples = 60000U;
    const auto p = make_token_distribution_from_probabilities(all_ids, target);
    const auto q = make_token_distribution_from_probabilities(ids, probabilities);
    std::array<std::uint64_t, 4> observed{};
    std::uint64_t accepted = 0;
    for (std::uint64_t request = 1U; request <= samples; ++request) {
        const SpeculationRngIdentity identity{17U, request, 13U};
        const auto key = speculation_rng_detail::identity_key(identity);
        const auto draft = q.sample(speculation_uniform01(identity, position, SpeculationRandomDrawClass::draft_proposal));
        const ResidentTokenDraft resident{position, draft, {ids.data(), probabilities.data(), 3U}};
        expect(valid_resident_token_draft(resident, position, 4U), "resident sparse q admits a valid zero-mass entry");
        const TokenDraft host{position, draft, q, {}};
        const auto draws = resident_token_uniforms(key, position, true);
        const auto decision = decide_token(p, &host, draws.plain, draws.accept, draws.residual);
        ++observed[decision.token];
        accepted += static_cast<std::uint64_t>(decision.accepted);
    }
    // At 60,000 draws, 0.013 is more than 6 standard errors for this
    // reference. The zero-mass token must never be emitted.
    for (std::size_t i = 0; i < target.size(); ++i) {
        const double frequency = static_cast<double>(observed[i]) / static_cast<double>(samples);
        expect(target[i] == 0.0 ? observed[i] == 0U : std::abs(frequency - target[i]) < 0.013,
               "sparse resident rejection preserves target mass, including tokens outside q");
    }
    expect(std::abs(static_cast<double>(accepted) / static_cast<double>(samples) - 0.3) < 0.013,
           "sparse rejection acceptance matches the overlap of p and q");
    constexpr std::array<double, 3> incomplete{0.6, 0.0, 0.2};
    expect(!valid_resident_token_draft({position, 0U, {ids.data(), incomplete.data(), 3U}}, position, 4U) &&
           !valid_resident_token_draft({position, 2U, {ids.data(), probabilities.data(), 3U}}, position, 4U),
           "resident sparse q rejects incomplete mass and an impossible draw");
}

void check_filtered_compact_distribution() {
    using namespace strix;
    constexpr std::array<float, 8> target{0.9F, 1.6F, 0.2F, 0.0F, -0.2F, -1.0F, 1.0F, -2.0F};
    constexpr std::array<float, 5> logits{1.2F, 0.5F, -0.5F, 0.1F, 1.8F};
    constexpr std::array<std::uint32_t, 5> candidates{6U, 1U, 3U, 7U, 2U};
    constexpr std::uint64_t position = 8231U;
    constexpr std::uint64_t trials = 60000U;
    for (const float temperature : {0.6F, 1.0F}) {
        for (const std::uint32_t top_k : {0U, 4U}) {
            const TokenSamplingPolicy policy{.temperature = temperature, .top_k = top_k, .top_p = 0.95F,
                .min_p = top_k == 0U ? 0.0F : 0.05F, .seed = 37U};
            const auto distribution = make_token_distribution(target, {}, policy);
            std::array<std::uint64_t, target.size()> plain_counts{}, spec_counts{};
            std::uint64_t accepted = 0U;
            for (std::uint64_t request = 1U; request <= trials; ++request) {
                TokenSampler sampler(policy, {.request_identity = request});
                const auto key = speculation_rng_detail::identity_key(sampler.rng_identity());
                const auto uniform = sampler.draft_uniform(position);
                std::array<std::uint32_t, candidates.size()> tokens{};
                std::array<double, candidates.size()> probabilities{};
                ResidentTokenDraft compact;
                const auto chosen = sample_compact_draft_row(logits.data(), candidates.data(),
                    static_cast<unsigned>(candidates.size()), static_cast<unsigned>(target.size()),
                    temperature, false, uniform, position, tokens.data(), probabilities.data(), compact);
                if (chosen >= candidates.size()) {
                    expect(false, "compact producer published a complete proposal");
                    return;
                }
                const TokenDraft proposal{position, compact.token,
                    make_token_distribution_from_probabilities(tokens, probabilities), {}};
                const auto draws = resident_token_uniforms(key, position, true);
                const auto decision = decide_token(distribution, &proposal, draws.plain, draws.accept, draws.residual);
                const auto plain = sampler.decide(target, position, nullptr);
                ++plain_counts[plain.token];
                ++spec_counts[decision.token];
                accepted += decision.accepted ? 1U : 0U;
            }
            double chi_squared = 0.0;
            for (std::size_t id = 0; id < target.size(); ++id) {
                const auto count = plain_counts[id] + spec_counts[id];
                if (distribution.probability(static_cast<std::uint32_t>(id)) == 0.0)
                    expect(count == 0U, "plain and speculative draws respect target filters");
                if (count == 0U) continue;
                const auto delta = static_cast<double>(plain_counts[id]) - static_cast<double>(spec_counts[id]);
                chi_squared += delta * delta / static_cast<double>(count);
            }
            std::cout << "Compact proposal vs serial T=" << temperature << " top_k=" << top_k
                      << " chi-square=" << chi_squared << " accepted=" << accepted << '/' << trials << '\n';
            expect(chi_squared < 32.0 && accepted > 0U && accepted < trials,
                   "compact proposal rejection and residual preserve the serial distribution");
        }
    }
}

void check_resident_default_policy() {
    using namespace strix;
    constexpr TokenSamplingPolicy policy{.temperature = 0.6F};
    constexpr TokenSamplerOptions options;
    const TokenSampler sampler(policy, options);
    const char* mode = ::strix::levers::raw("STRIX_RESIDENT_DRAFT_VERIFY");
    const bool automatic = !mode || !*mode;
    const bool forced = mode && std::string_view(mode) == "1";
    expect(spec::resident_block_pass_requested(nullptr, true) == forced,
           "greedy resident verification requires the explicit override");
    expect(!spec::served_block_verify_enabled(false), "automatic drafter keeps its incumbent source selector");
    const bool named = spec::served_block_verify_enabled(true);
    const char* named_mode = ::strix::levers::raw("STRIX_SERVE_BLOCK_VERIFY");
    expect(named == ((automatic || forced) && (envcfg::parse_flag(named_mode, true, EnvFlagMatch::exact))),
           "a named block uses resident verification by default with an A/B override");
    expect(spec::served_block_verify_rows(0U, true, true, false) ==
               (spec::served_block_screened_head_enabled() ? 2U : 1U) &&
           spec::served_block_verify_rows(0U, true, false, false) == 0U &&
           spec::served_block_verify_rows(0U, false, true, true) == 0U,
           "a served resident block has the tape and preserves the incumbent path on decline");
    expect(spec::resident_block_pass_requested(nullptr, false, named) == (forced || named),
           "a named greedy block is independent of the sampled tier");
    const char* width_raw = envcfg::lookup_unrecorded("STRIX_SERVE_BLOCK_VERIFY_ADAPTIVE_WIDTH");
    const std::string_view width_mode = width_raw ? width_raw : "";
    expect(spec::served_block_adaptive_width_enabled() == (width_mode != "0"),
           "cohort adaptive depth is available by default");
    expect(spec::served_block_adaptive_width_enabled(false) == (width_mode == "1"),
           "single resident lane needs explicit adaptive width opt-in");
    expect(!spec::resident_block_pass_requested(&sampler, false),
           "resident sampled verification requires an admitted target tier");
    expect(spec::resident_block_pass_requested(&sampler, true) ==
           ((automatic || forced) && device_draft_sampling_enabled(policy)),
           "sampled resident verification applies by default when the device path is available");
}

struct Interval {
    double begin = 0.0;
    double end = 0.0;
};

std::vector<Interval> cdf_intervals(std::span<const double> weights, bool descending) {
    std::vector<std::size_t> order(weights.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (descending) {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return weights[a] != weights[b] ? weights[a] > weights[b] : a < b;
        });
    }
    std::vector<Interval> intervals(weights.size());
    double cumulative = 0.0;
    for (const auto token : order) {
        intervals[token].begin = cumulative;
        cumulative += weights[token];
        intervals[token].end = cumulative;
    }
    return intervals;
}

double cdf_agreement(std::span<const double> p, std::span<const double> q, bool descending) {
    const auto a = cdf_intervals(p, descending);
    const auto b = cdf_intervals(q, descending);
    double agreement = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        agreement += std::max(0.0, std::min(a[i].end, b[i].end) - std::max(a[i].begin, b[i].begin));
    }
    return agreement;
}

double gumbel_agreement(std::span<const double> p, std::span<const double> q) {
    // Shared Gumbels are shared exponential clocks. Token i wins both races
    // with probability 1 / sum_j max(p[j]/p[i], q[j]/q[i]).
    std::vector<std::size_t> common;
    long double p_right = 0.0L;
    long double q_left = 0.0L;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) {
            p_right += p[i];
            if (q[i] > 0.0) {
                common.push_back(i);
            }
        } else {
            q_left += q[i];
        }
    }
    // Split the maximum by the likelihood ratio to evaluate every denominator in one sweep.
    std::sort(common.begin(), common.end(), [&](std::size_t a, std::size_t b) {
        return p[a] / q[a] < p[b] / q[b];
    });
    long double agreement = 0.0L;
    for (const auto token : common) {
        agreement += 1.0L / (p_right / p[token] + q_left / q[token]);
        p_right -= p[token];
        q_left += q[token];
    }
    return static_cast<double>(agreement);
}

std::vector<double> dense(const strix::TokenDistribution& distribution, std::size_t vocab) {
    std::vector<double> result(vocab);
    for (std::size_t i = 0; i < distribution.tokens().size(); ++i) {
        result[distribution.tokens()[i]] = distribution.probabilities()[i];
    }
    return result;
}

void print_coupling_table() {
    constexpr strix::SpeculationRngIdentity identity{1729, 21, 1};
    using Draw = strix::SpeculationRandomDrawClass;
    std::cout << "\nV | sigma | T | top_p | argmax | token-ID CDF | ranked CDF | rejection | shared Gumbel\n"
                 "---:|---:|---:|---:|---:|---:|---:|---:|---:\n"
              << std::fixed << std::setprecision(6);
    for (const std::size_t vocab : {32768U, 1024U}) {
        std::vector<float> logits(vocab);
        std::vector<double> noise(vocab);
        for (std::size_t i = 0; i < vocab; ++i) {
            logits[i] = static_cast<float>(-std::log(static_cast<double>(i + 1U)));
        }
        for (std::size_t i = vocab - 1U; i > 0; --i) {
            const auto j = strix::speculation_random_u64(identity, i, Draw::draft_proposal) % (i + 1U);
            std::swap(logits[i], logits[static_cast<std::size_t>(j)]);
        }
        for (std::size_t i = 0; i < vocab; ++i) {
            const double radius = std::sqrt(-2.0 * std::log(
                1.0 - strix::speculation_uniform01(identity, i, Draw::draft_proposal, 1)));
            noise[i] = radius * std::cos(6.2831853071795864769 *
                strix::speculation_uniform01(identity, i, Draw::draft_proposal, 2));
        }
        for (const double sigma : {0.1, 0.3, 1.0}) {
            std::vector<float> perturbed(vocab);
            for (std::size_t i = 0; i < vocab; ++i) {
                perturbed[i] = static_cast<float>(static_cast<double>(logits[i]) + sigma * noise[i]);
            }
            for (const float temperature : {0.7F, 1.0F}) {
                for (const float top_p : {1.0F, 0.9F}) {
                    strix::TokenSamplingPolicy policy;
                    policy.temperature = temperature;
                    policy.top_p = top_p;
                    const auto target = dense(strix::make_token_distribution(logits, {}, policy), vocab);
                    const auto draft = dense(strix::make_token_distribution(perturbed, {}, policy), vocab);
                    const auto draft_argmax = static_cast<std::size_t>(
                        std::max_element(draft.begin(), draft.end()) - draft.begin());
                    double overlap = 0.0;
                    for (std::size_t i = 0; i < vocab; ++i) {
                        overlap += std::min(target[i], draft[i]);
                    }
                    std::cout << vocab << " | " << sigma << " | " << temperature << " | " << top_p
                              << " | " << target[draft_argmax] << " | " << cdf_agreement(target, draft, false)
                              << " | " << cdf_agreement(target, draft, true) << " | " << overlap
                              << " | " << gumbel_agreement(target, draft) << '\n';
                }
            }
        }
    }
}

void check_chain_joint() {
    // Index 3 is the start-of-sequence row. Rows 0..2 condition on the last emitted token.
    constexpr std::size_t vocab = 3;
    constexpr std::uint32_t trials = 200'000;
    constexpr std::array<std::uint32_t, vocab> ids{0, 1, 2};
    constexpr std::array<std::array<double, vocab>, vocab + 1U> target{{
        {0.50, 0.25, 0.25}, {0.25, 0.50, 0.25}, {0.25, 0.25, 0.50}, {0.25, 0.375, 0.375},
    }};
    constexpr std::array<std::array<double, vocab>, vocab + 1U> draft{{
        {0.25, 0.25, 0.50}, {0.375, 0.375, 0.25}, {0.50, 0.25, 0.25}, {0.50, 0.25, 0.25},
    }};
    std::array<strix::TokenDistribution, vocab + 1U> p;
    std::array<strix::TokenDraft, vocab + 1U> q;
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = strix::make_token_distribution_from_probabilities(ids, target[i]);
        q[i].distribution = strix::make_token_distribution_from_probabilities(ids, draft[i]);
    }

    std::array<std::uint32_t, vocab * vocab * vocab> counts{};
    std::uint32_t full_window_bonus = 0;
    std::uint32_t rejected_windows = 0;
    using Draw = strix::SpeculationRandomDrawClass;
    for (std::uint32_t trial = 0; trial < trials; ++trial) {
        const strix::SpeculationRngIdentity rng{877, trial + 1U, 12};
        std::array<std::uint32_t, 3> tokens{};
        std::size_t emitted = 0;
        std::size_t prior = vocab;
        while (emitted < tokens.size()) {
            const auto depth = tokens.size() - emitted - 1U;
            std::array<strix::TokenDraft*, 2> proposals{};
            // Use separate slots because a Markov row can repeat within the draft chain.
            std::array<std::uint32_t, 2> proposed_tokens{};
            auto projected = prior;
            const std::uint64_t start = 51U + emitted;
            for (std::size_t i = 0; i < depth; ++i) {
                proposals[i] = &q[projected];
                proposed_tokens[i] = q[projected].distribution.sample(
                    strix::speculation_uniform01(rng, start + i, Draw::draft_proposal));
                projected = proposed_tokens[i];
            }
            bool rejected = false;
            for (std::size_t i = 0; i < depth; ++i) {
                const auto pos = start + i;
                proposals[i]->token = proposed_tokens[i];
                proposals[i]->position = pos;
                const auto decision = strix::decide_token(p[prior], proposals[i], 0.0,
                    strix::speculation_uniform01(rng, pos, Draw::draft_acceptance),
                    strix::speculation_uniform01(rng, pos, Draw::residual_fallback));
                tokens[emitted++] = decision.token;
                prior = decision.token;
                if (!decision.accepted) {
                    ++rejected_windows;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const auto bonus = strix::decide_token(p[prior], nullptr,
                    strix::speculation_uniform01(rng, start + depth, Draw::serial_target), 0.0, 0.0);
                tokens[emitted++] = bonus.token;
                prior = bonus.token;
                if (depth == 2) {
                    ++full_window_bonus;
                }
            }
        }
        ++counts[(tokens[0] * vocab + tokens[1]) * vocab + tokens[2]];
    }
    double statistic = 0.0;
    for (std::size_t a = 0; a < vocab; ++a) {
        for (std::size_t b = 0; b < vocab; ++b) {
            for (std::size_t c = 0; c < vocab; ++c) {
                const double expected = trials * target[vocab][a] * target[a][b] * target[b][c];
                const double difference = counts[(a * vocab + b) * vocab + c] - expected;
                statistic += difference * difference / expected;
            }
        }
    }
    std::cout << "Three-position chain chi-square=" << statistic << " df=26 cutoff=70"
              << ", full-window bonuses=" << full_window_bonus << ", rejected windows=" << rejected_windows << '\n';
    expect(statistic < 70.0 && full_window_bonus > 0 && rejected_windows > 0,
           "stochastic chain with a bonus matches the target three-position joint");

    const strix::TokenSamplingPolicy zero_temperature;
    const std::array<std::uint32_t, 3> target_greedy{2, 1, 0};
    const std::array<double, 1> mass{1.0};
    for (const auto candidates : {std::array<std::uint32_t, 2>{2, 0}, std::array<std::uint32_t, 2>{2, 1}}) {
        const auto greedy = strix::verify_greedy_candidates({candidates, target_greedy, 3, {}});
        std::vector<std::uint32_t> point_mass_output;
        for (std::size_t i = 0; i < target_greedy.size(); ++i) {
            const auto point_target = strix::make_token_distribution_from_probabilities(
                std::span<const std::uint32_t>(target_greedy).subspan(i, 1), mass);
            if (i == candidates.size()) {
                point_mass_output.push_back(strix::decide_token(point_target, nullptr, 0.7, 0.0, 0.0).token);
                break;
            }
            const strix::TokenDraft point_draft{51U + i, candidates[i],
                strix::make_token_distribution_from_probabilities(
                    std::span<const std::uint32_t>(candidates).subspan(i, 1), mass), {}};
            const auto decision = strix::decide_token(point_target, &point_draft, 0.0, 0.4, 0.2);
            point_mass_output.push_back(decision.token);
            if (!decision.accepted) {
                break;
            }
        }
        expect(!strix::token_sampling_enabled(zero_temperature) && point_mass_output == greedy.valid_tokens,
               "temperature zero bypasses the stochastic sampler and its point-mass limit matches greedy");
    }
}

void check_filtered_logits_against_plain() {
    using namespace strix;
    constexpr std::array target{0.3F, 0.1F, 0.7F, 0.0F, -0.5F, -0.8F, -1.0F, -1.6F};
    constexpr std::array proposal{0.4F, 0.9F, -0.2F, -0.1F, 0.5F};
    constexpr std::array<std::uint32_t, proposal.size()> proposal_ids{0, 1, 2, 4, 6};
    constexpr std::uint64_t trials = 40'000;
    constexpr std::array<TokenSamplingPolicy, 5> filters{
        TokenSamplingPolicy{}, {.top_k = 5}, {.top_p = 0.85F}, {.min_p = 0.20F},
        {.top_k = 6, .top_p = 0.90F, .min_p = 0.15F},
    };
    for (const float temperature : {0.6F, 1.0F}) {
        for (auto policy : filters) {
            policy.temperature = temperature;
            policy.seed = 0x7d27ce11U;
            TokenSampler serial(policy, {});
            TokenSampler speculative(policy, {});
            std::array<std::uint32_t, target.size()> plain_counts{}, spec_counts{};
            for (std::uint64_t i = 0; i < trials; ++i) {
                // Disjoint positions give independent samples for the two-sample Pearson test.
                const auto position = 2U * i;
                ++plain_counts[serial.decide(target, position + 1U, nullptr).token];
                const std::array drafts{speculative.draft(proposal, proposal_ids, position)};
                const auto decisions = speculative.decide_rows(1, position, drafts, {},
                    [&](std::uint32_t) { return std::span<const float>(target); });
                ++spec_counts[decisions.front().token];
            }
            const auto distribution = make_token_distribution(target, {}, policy);
            double chi_square = 0.0;
            for (std::uint32_t token = 0; token < target.size(); ++token) {
                if (distribution.probability(token) == 0.0) {
                    expect(plain_counts[token] == 0 && spec_counts[token] == 0, "filtered token has no mass");
                    continue;
                }
                const double pooled = static_cast<double>(plain_counts[token]) + spec_counts[token];
                expect(pooled >= 10.0, "filtered chi-square bin count");
                if (pooled >= 10.0) {
                    const double delta = static_cast<double>(plain_counts[token]) - spec_counts[token];
                    chi_square += delta * delta / pooled;
                }
            }
            const auto& stats = speculative.stats();
            expect(stats.accepted > 0 && stats.rejected > 0 && stats.accepted + stats.rejected == trials,
                   "filtered verification exercised acceptance and residual sampling");
            std::cout << "Filtered logits T=" << temperature << " k=" << policy.top_k
                      << " p=" << policy.top_p << " min_p=" << policy.min_p
                      << " chi-square=" << chi_square << " df=" << distribution.tokens().size() - 1U
                      << " accepted=" << stats.accepted << '/' << trials << '\n';
            // Conservative across the ten test cases, even at the largest df (7).
            expect(chi_square < 32.0, "rejection sampling matches the serial sampler's token frequencies");
        }
    }
}

}  // namespace

int main() {
    constexpr std::uint64_t samples = 100000;
    constexpr double frequency_tolerance = 0.01;
    constexpr double acceptance_tolerance = 0.01;

    const std::array<double, 4> target{
        0.10, 0.20, 0.30, 0.40,
    };
    const std::array<double, 4> draft{
        0.40, 0.10, 0.40, 0.10,
    };

    std::array<std::uint64_t, 4> output_counts{};
    std::uint64_t accepted = 0;

    for (std::uint64_t sample = 0;
         sample < samples;
         ++sample) {
        strix::SpeculationRngIdentity target_rng;
        target_rng.seed = 0x123456789abcdef0ULL;
        target_rng.request_identity = sample + 1ULL;
        target_rng.sampling_policy_identity =
            0x1111222233334444ULL;

        auto draft_rng = target_rng;
        draft_rng.sampling_policy_identity =
            0x5555666677778888ULL;

        const auto draft_uniform =
            strix::speculation_uniform01(
                draft_rng,
                17,
                strix::SpeculationRandomDrawClass::
                    serial_target);
        const auto draft_token =
            sample_categorical(
                draft,
                draft_uniform);

        strix::SpeculativeSamplingStepRequest request;
        request.target_probabilities = target;
        request.draft_probabilities = draft;
        request.draft_token = draft_token;
        request.rng = target_rng;
        request.absolute_position = 17;

        const auto result =
            strix::verify_speculative_sample(
                request);
        ++output_counts[result.token];
        if (result.accepted) {
            ++accepted;
        }
    }

    for (std::size_t index = 0;
         index < target.size();
         ++index) {
        const auto observed =
            static_cast<double>(
                output_counts[index]) /
            static_cast<double>(
                samples);
        expect(
            std::abs(
                observed -
                target[index]) <=
                frequency_tolerance,
            "speculative sampled output marginal matches target distribution");
    }

    double expected_acceptance = 0.0;
    for (std::size_t index = 0;
         index < target.size();
         ++index) {
        expected_acceptance +=
            std::min(
                target[index],
                draft[index]);
    }
    const auto observed_acceptance =
        static_cast<double>(accepted) /
        static_cast<double>(samples);
    expect(
        std::abs(
            observed_acceptance -
            expected_acceptance) <=
            acceptance_tolerance,
        "speculative draft acceptance rate matches sum(min(p,q))");

    const std::array<double, 3> equal{
        0.2, 0.3, 0.5,
    };
    for (std::uint64_t sample = 0;
         sample < 1024;
         ++sample) {
        strix::SpeculationRngIdentity identity;
        identity.seed = 99;
        identity.request_identity =
            0x10000ULL + sample;
        identity.sampling_policy_identity =
            0x20000ULL;

        const auto uniform =
            strix::speculation_uniform01(
                identity,
                23,
                strix::SpeculationRandomDrawClass::
                    serial_target);
        const auto token =
            sample_categorical(
                equal,
                uniform);

        strix::SpeculativeSamplingStepRequest request;
        request.target_probabilities = equal;
        request.draft_probabilities = equal;
        request.draft_token = token;
        request.rng = identity;
        request.absolute_position = 23;

        const auto result =
            strix::verify_speculative_sample(
                request);
        expect(
            result.accepted &&
                !result.used_residual &&
                result.token == token &&
                std::abs(
                    result.acceptance_probability -
                    1.0) < 1e-15,
            "identical target/draft distributions accept every draft sample");
    }

    check_chain_joint();
    check_resident_sparse_distribution();
    check_filtered_logits_against_plain();
    check_filtered_compact_distribution();
    check_resident_default_policy();
    print_coupling_table();
    if (failures == 0) std::cout << "speculation sampling distribution tests passed\n";
    return failures == 0 ? 0 : 1;
}
