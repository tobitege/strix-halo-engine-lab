#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/numeric/math_gfx1151.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace moe = strix::moe;
namespace gfx = strix::numeric::gfx1151;
constexpr auto experts = moe::kGfx1151RouteExperts;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

void require(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

struct PowersOfTwo {
    // Exact exponent values to isolate division and the addition tree from the math tables.
    static float exp(float z) { return std::exp2(z); }
};

constexpr moe::RoutePolicy make_policy(unsigned k, bool normalize) {
    return {.score = moe::RouteScore::softmax, .experts = experts, .top_k = k,
            .renormalize = normalize, .renorm_eps = 0.0F, .math = moe::RouteMath::gfx1151_v1};
}

void test_policy() {
    static_assert(moe::RoutePolicy{}.math == moe::RouteMath::native);
    // A family policy that names no math (the GLM-5 value, bound from its model TOML) keeps native math.
    static_assert(moe::route_policy_named("sigmoid", true, "ordered_bits", "ascending_id", 288U, 8U, true, true,
                                          1e-20F, 2.5F).math == moe::RouteMath::native);
    static_assert(!moe::validate(make_policy(1, true)) && !moe::validate(make_policy(16, false)));
    static_assert(moe::validate(make_policy(17, true)) != nullptr);
    auto p = make_policy(4, true);
    p.selection_bias = true;
    require(moe::validate(p), "gfx1151 accepted a biased route");
    p = make_policy(4, true);
    p.experts = 256;
    require(moe::validate(p), "gfx1151 accepted a different expert count");
    p = make_policy(1, true);
    p.renorm_single = false;
    require(moe::validate(p), "gfx1151 accepted skipping normalization for top-1");
}

void test_fold_and_order() {
    std::array<float, experts> logits;
    logits.fill(neg_inf);
    logits[0] = 0.0F;
    logits[256] = logits[128] = logits[384] = -24.0F;
    std::array<std::uint32_t, 5> ids{};
    std::array<float, 5> weights{};
    moe::route_rows_ref<PowersOfTwo>(make_policy(5, false), logits, {}, ids, weights);
    constexpr std::array<std::uint32_t, 5> want{0U, 128U, 256U, 384U, 1U};
    require(ids == want, "ties, zero-probability -inf logits, or selection order changed");
    require(std::bit_cast<std::uint32_t>(weights[0]) == 0x3f7ffffeU, "per-lane/halving fold or full division changed");
    require(std::bit_cast<std::uint32_t>(weights[1]) == 0x337ffffeU, "small full-softmax weight changed");
    require(std::bit_cast<std::uint32_t>(weights[4]) == 0U, "zero-probability weight changed");
    require(moe::route_status_from_last_id(ids.back(), experts) == moe::RouteStatus::ok, "finite row marked invalid");

    std::array<float, experts> scores;
    moe::route_gfx1151_scores_ref(logits, scores, PowersOfTwo::exp);
    float selected_sum = 0.0F;
    for (const auto id : want) selected_sum = selected_sum + scores[id];
    moe::route_rows_ref<PowersOfTwo>(make_policy(5, true), logits, {}, ids, weights);
    require(ids == want, "normalization changed expert slots");
    for (unsigned slot = 0; slot < ids.size(); ++slot)
        require(weights[slot] == scores[want[slot]] / selected_sum, "slot-order normalization changed");

    moe::route_rows_ref<PowersOfTwo>(make_policy(1, true), logits, {}, std::span{ids}.first(1), std::span{weights}.first(1));
    require(ids[0] == 0U && weights[0] == 1.0F, "top-1 normalization changed");

    // Adding three half-ULPs after the largest score rounds each away.
    // Summing them first (for example by ascending expert ID) changes the result.
    scores.fill(0.0F);
    scores[7] = 1.0F;
    scores[1] = scores[2] = scores[3] = 0x1p-24F;
    moe::route_select_ref(make_policy(4, true), scores, {}, std::span{ids}.first(4), std::span{weights}.first(4));
    require(ids[0] == 7U && ids[1] == 1U && weights[0] == 1.0F && weights[1] == 0x1p-24F,
            "slot-order renormalization changed the half-ULP fold");
}

void test_nonfinite() {
    std::array<float, 3U * experts> logits;
    logits.fill(neg_inf);
    logits[experts] = nan;
    logits[2U * experts] = 0.0F;
    logits[3U * experts - 1U] = 0.0F;

    const auto exp = [](float z) { return gfx::amd_expf({}, z); };  // only exp(0), exp(-inf), and NaN
    for (const bool normalize : {false, true}) {
        const auto p = make_policy(2, normalize);
        for (unsigned row = 0; row < 3U; ++row) {
            std::array<float, experts> scores;
            std::array<float, 2> weights;
            std::array<std::uint32_t, 2> ids;
            moe::route_gfx1151_scores_ref(std::span{logits}.subspan(row * experts).first<experts>(), scores, exp);
            moe::route_select_ref(p, scores, {}, ids, weights);
            if (row < 2U) {
                require(ids[0] == experts && ids[1] == experts, "all-masked row lost sentinel IDs");
                require(moe::route_status_from_last_id(ids.back(), experts) == moe::RouteStatus::invalid_route,
                        "all-masked row lost invalid_route");
                for (const float weight : weights)
                    require(normalize ? std::isnan(weight) : weight == neg_inf, "empty-slot weight changed");
            } else {
                require(ids[0] == 0U && ids[1] == experts - 1U && weights[0] == 0.5F && weights[1] == 0.5F,
                        "gfx1151 exp binding or tie order changed");
            }
        }
    }

    std::array<float, experts> scores;
    scores.fill(nan);
    scores[9] = 0.5F;
    std::array<float, 2> weights;
    std::array<std::uint32_t, 2> ids;
    moe::route_select_ref(make_policy(2, false), scores, {}, ids, weights);
    require(ids[0] == 9U && ids[1] == experts && weights[0] == 0.5F && weights[1] == neg_inf,
            "selector changed the partially masked probability contract");
}

// Pre-descriptor 512-expert tree oracle (fc3fa04233 route_gfx1151_scores_ref), kept only as this fixture's oracle.
template <class Exp>
void before_scores_512(const float* logits, float* scores, const Exp& exp) {
    float maximum = neg_inf;
    for (unsigned i = 0; i < experts; ++i) maximum = std::fmax(maximum, logits[i]);
    std::array<float, moe::kGfx1151RouteLanes> partial{};
    for (unsigned lane = 0; lane < moe::kGfx1151RouteLanes; ++lane) {
        const auto upper = lane + moe::kGfx1151RouteLanes;
        scores[lane] = exp(logits[lane] - maximum);
        scores[upper] = exp(logits[upper] - maximum);
        partial[lane] = (0.0F + scores[lane]) + scores[upper];
    }
    for (unsigned stride = moe::kGfx1151RouteLanes / 2U; stride != 0U; stride >>= 1U)
        for (unsigned lane = 0; lane < stride; ++lane) partial[lane] = partial[lane] + partial[lane + stride];
    for (unsigned i = 0; i < experts; ++i) scores[i] = scores[i] / partial[0];
}
// Independent one-per-lane oracle: lane l holds 0 + p[l]; the same 128-to-1 halving sum over the 256 lanes (the
// order of src/cuda/core/route_softmax.cuh per_lane == 1).
template <class Exp>
void one_per_lane_scores(const float* logits, unsigned n, float* scores, const Exp& exp) {
    float maximum = neg_inf;
    for (unsigned i = 0; i < n; ++i) maximum = std::fmax(maximum, logits[i]);
    std::vector<float> partial(n);
    for (unsigned i = 0; i < n; ++i) partial[i] = 0.0F + (scores[i] = exp(logits[i] - maximum));
    for (unsigned stride = n / 2U; stride != 0U; stride >>= 1U)
        for (unsigned i = 0; i < stride; ++i) partial[i] = partial[i] + partial[i + stride];
    for (unsigned i = 0; i < n; ++i) scores[i] = scores[i] / partial[0];
}
std::vector<float> fixture_logits(unsigned n, unsigned rows) {
    std::vector<float> z(static_cast<std::size_t>(n) * rows);
    std::uint32_t r = 0x9e3779b9U;
    for (auto& v : z) {
        r = r * 1664525U + 1013904223U;
        v = (r >> 29U) == 0U ? neg_inf : static_cast<float>(static_cast<int>(r >> 20U) % 640 - 320) / 64.0F;  // ties on 1/64
    }
    return z;
}
std::uint64_t digest(std::uint64_t x, const void* data, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) x = (x ^ static_cast<const unsigned char*>(data)[i]) * 0x100000001b3ULL;
    return x;
}
moe::RoutePolicy descriptor_policy(std::int64_t e, std::int64_t k, bool normalize) {
    return {.score = moe::RouteScore::softmax, .experts = strix::model::narrow<std::uint32_t>(e),
            .top_k = strix::model::narrow<std::uint32_t>(k), .renormalize = normalize, .renorm_eps = 0.0F,
            .math = moe::RouteMath::gfx1151_v1};
}
template <class Scores>
std::uint64_t rows_digest(const moe::RoutePolicy& p, const std::vector<float>& z, unsigned rows, bool via_rows_ref,
                          const Scores& oracle) {
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(rows) * p.top_k);
    std::vector<float> weights(ids.size()), scores(p.experts);
    if (via_rows_ref) {
        moe::route_rows_ref<PowersOfTwo>(p, z, {}, ids, weights);
    } else {
        for (unsigned row = 0; row < rows; ++row) {
            oracle(z.data() + std::size_t{row} * p.experts, scores.data());
            moe::route_select_ref(p, scores, {}, std::span{ids}.subspan(std::size_t{row} * p.top_k, p.top_k),
                                  std::span{weights}.subspan(std::size_t{row} * p.top_k, p.top_k));
        }
    }
    std::uint64_t x = 0xcbf29ce484222325ULL;
    x = digest(x, ids.data(), ids.size() * sizeof(std::uint32_t));
    return digest(x, weights.data(), weights.size() * sizeof(float));
}

// route_tree_flash_next_fixture / route_tree_qwen4_35b_a3b_fixture: the policy's experts / top_k come from the model
// descriptors; the 512-expert tree keeps its exact fold (digest before == after == pinned), the 256-expert tree is the
// one-per-lane fold of the CUDA instance, admitted by validate_instance and still refused by validate(policy).
void test_descriptor_instances() {
    namespace fn = strix::model_data::qwen3_8_flash_next;
    namespace q4 = strix::model_data::qwen4_35b_a3b;
    constexpr unsigned rows = 9U;
    const auto exp = PowersOfTwo::exp;
    for (const bool normalize : {false, true}) {
        const auto flash = descriptor_policy(fn::moe::experts, fn::moe::top_k, normalize);
        require(flash.experts == experts && !moe::validate(flash) && !moe::validate_instance(flash), "Flash Next policy");
        const auto z = fixture_logits(flash.experts, rows);
        std::uint64_t scores_before = 0xcbf29ce484222325ULL, scores_after = scores_before;
        for (unsigned row = 0; row < rows; ++row) {
            std::array<float, experts> a, b;
            before_scores_512(z.data() + std::size_t{row} * experts, a.data(), exp);
            moe::route_gfx1151_scores_ref(std::span<const float, experts>(z.data() + std::size_t{row} * experts, experts), b, exp);
            scores_before = digest(scores_before, a.data(), sizeof a);
            scores_after = digest(scores_after, b.data(), sizeof b);
        }
        const auto before = rows_digest(flash, z, rows, false, [&](const float* l, float* s) { before_scores_512(l, s, exp); });
        const auto after = rows_digest(flash, z, rows, true, [](const float*, float*) {});
        const std::uint64_t pinned = normalize ? 0xab2e41f1815ed928ULL : 0xfc92cbda8d91f39eULL;
        if (scores_before != scores_after || before != after || after != pinned)
            std::fprintf(stderr, "flash tree digest: scores %llx/%llx rows %llx/%llx\n", static_cast<unsigned long long>(scores_before),
                         static_cast<unsigned long long>(scores_after), static_cast<unsigned long long>(before),
                         static_cast<unsigned long long>(after));
        require(scores_before == scores_after && before == after && after == pinned,
                "512-expert tree fold or selection changed (route_tree_flash_next_fixture)");

        const auto qwen4 = descriptor_policy(q4::moe::experts, q4::moe::top_k, normalize);
        require(moe::validate(qwen4) != nullptr, "the default validator must stay bound to the 512-expert instance");
        require(!moe::validate_instance(qwen4) && !moe::validate(qwen4, moe::kGfx1151RouteExpertsOnePerLane),
                "Qwen4-35B-A3B policy refused by its own instance");
        const auto z4 = fixture_logits(qwen4.experts, rows);
        const auto oracle4 = rows_digest(qwen4, z4, rows, false,
                                         [&](const float* l, float* s) { one_per_lane_scores(l, qwen4.experts, s, exp); });
        const auto rows4 = rows_digest(qwen4, z4, rows, true, [](const float*, float*) {});
        const std::uint64_t pinned4 = normalize ? 0xc5c422ddc5230e46ULL : 0x1451275198c73a03ULL;
        if (oracle4 != rows4 || rows4 != pinned4)
            std::fprintf(stderr, "qwen4 tree digest: oracle %llx rows %llx\n", static_cast<unsigned long long>(oracle4),
                         static_cast<unsigned long long>(rows4));
        require(oracle4 == rows4 && rows4 == pinned4, "256-expert tree fold changed (route_tree_qwen4_35b_a3b_fixture)");
    }
    auto odd = descriptor_policy(384, 8, true);
    require(moe::gfx1151_route_instance_experts(odd.experts) == 0U && moe::validate_instance(odd) != nullptr,
            "a gfx1151 policy without a tree instance was admitted");
    odd.math = moe::RouteMath::native;
    require(!moe::validate_instance(odd), "a native policy depends on the gfx1151 instance");
}

}  // namespace

int main() {
    test_policy();
    test_fold_and_order();
    test_nonfinite();
    test_descriptor_instances();
    std::puts("F3G host: gfx1151 route policy, fold, slots and invalid_route PASS");
}
