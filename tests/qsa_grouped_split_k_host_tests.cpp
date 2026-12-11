// Host checks of the head-grouped split-K plan (attn_core/eager_selected_split_plan.hpp GroupedSplitK) and a host
// model of the online softmax of eager_selected::split_partial_grouped / split_merge_head.
#include "attn_core/eager_selected_split_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strix::attn_core::eager_selected;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using P = GroupedSplitK;

// Qwen 3.6 35B-A3B QSA shape: 16 query heads over 2 KV heads, head_dim 256, 2048 + 3 selected slots.
static_assert(P::group(16U, 2U) == 8U && P::group(16U, 4U) == 4U && P::group(16U, 1U) == 0U);
static_assert(P::group(16U, 3U) == 0U && P::group(16U, 0U) == 0U && P::group(24U, 4U) == 6U);
static_assert(P::count(1U, 2U, 2051U) == 32U && P::count(2U, 2U, 2051U) == 32U);
static_assert(P::count(4U, 2U, 2051U) == 16U && P::count(8U, 2U, 2051U) == 8U);
static_assert(P::count(1U, 2U, 100U) == 7U && P::count(1U, 2U, 1U) == 1U && P::count(0U, 2U, 9U) == 0U);
static_assert(P::count(16U, 16U, 2051U) == 1U && P::count(1U, 2U, 0U) == 0U);
static_assert(P::within(1U, 2U, 2051U, 2051U, 256U) == 8U && P::within(1U, 2U, 2051U, 8256U, 256U) == 32U);
static_assert(P::fits(32U, 2051U, 256U, 8192U, 64U) && !P::fits(32U, 2051U, 256U, 8191U, 64U));
static_assert(!P::fits(32U, 2051U, 256U, 8192U, 63U) && !P::fits(33U, 4096U, 256U, 1U << 20U, 1U << 20U));
static_assert(!P::fits(0U, 2051U, 256U, 8192U, 64U) && !P::fits(4U, 3U, 256U, 8192U, 64U));
static_assert(!P::fits(4U, 2051U, 255U, 8192U, 64U) && !P::fits(4U, 2051U, 288U, 1U << 20U, 64U));
static_assert(P::extent_floats_per_head(256U) == 32ULL * 258ULL);

void plan_invariants() {
    for (const unsigned rows : {1U, 2U, 3U, 4U, 8U, 16U, 32U})
        for (const unsigned kv : {1U, 2U, 4U, 8U})
            for (unsigned selected = 1U; selected <= 4200U; selected += (selected < 300U ? 1U : 37U)) {
                const auto splits = P::count(rows, kv, selected);
                const auto tiles = (selected + P::tile - 1U) / P::tile;
                require(splits >= 1U && splits <= P::max_splits(rows) && splits <= tiles, "split count clamps");
                const auto groups = static_cast<unsigned long long>(rows) * kv * splits;
                // Either the workgroup target is met or a clamp (tiles, max_splits) binds.
                require(groups >= P::target_workgroups || splits == tiles || splits == P::max_splits(rows),
                        "workgroup target or a clamp");
                if (splits > 1U)
                    require(static_cast<unsigned long long>(rows) * kv * (splits - 1U) < P::target_workgroups,
                            "smallest count reaching the target");
                std::vector<unsigned> covered(selected, 0U);
                require(P::boundary(selected, splits, 0U) == 0U && P::boundary(selected, splits, splits) == selected,
                        "splits cover [0, selected)");
                for (unsigned s = 0; s < splits; ++s) {
                    const auto b = P::boundary(selected, splits, s), e = P::boundary(selected, splits, s + 1U);
                    require(b < e, "every split owns at least one slot");
                    require(e - b <= selected / splits + 1U, "balanced split ranges");
                    for (auto i = b; i < e; ++i) ++covered[i];
                }
                require(std::all_of(covered.begin(), covered.end(), [](unsigned c) { return c == 1U; }),
                        "each slot is in exactly one split");
                const auto capacity = static_cast<unsigned long long>(selected) + 3ULL;
                const auto fitted = P::within(rows, kv, selected, capacity, 256U);
                require(fitted <= splits && static_cast<unsigned long long>(fitted) * 256U <= capacity,
                        "capacity-limited count");
                if (fitted) require(P::fits(fitted, selected, 256U, capacity, 256U), "capacity plan admits");
                require(P::fits(splits, selected, 256U, P::extent_floats_per_head(256U), 2ULL * P::narrow_max_splits),
                        "the dedicated extent holds every plan");
            }
}

// One head: FP32 model of split_partial_grouped (tile of 16, lane-parallel weights, butterfly sums) and of
// split_merge_head, versus single-pass FP32 and FP64 references.
struct Partial {
    float maximum = -std::numeric_limits<float>::infinity(), sum = 0.0F;
    std::vector<float> numerator;
};

float butterfly_sum(std::vector<float> v) {  // xor-shuffle tree over 32 lanes, as on the device
    v.resize(32U, 0.0F);
    for (unsigned d = 16U; d != 0U; d >>= 1U) {
        std::vector<float> next(32U);
        for (unsigned l = 0; l < 32U; ++l) next[l] = v[l] + v[l ^ d];
        v = next;
    }
    return v[0];
}

struct Errors {
    double grouped = 0.0, single = 0.0;
};

Errors compare(unsigned selected, unsigned splits, unsigned dim, std::mt19937& rng, float spread) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> scores(selected), values(static_cast<std::size_t>(selected) * dim);
    for (auto& s : scores) s = spread * normal(rng);
    for (auto& v : values) v = normal(rng);
    std::vector<Partial> parts(splits);
    for (unsigned split = 0; split < splits; ++split) {
        auto& p = parts[split];
        p.numerator.assign(dim, 0.0F);
        const auto end = P::boundary(selected, splits, split + 1U);
        for (auto start = P::boundary(selected, splits, split); start < end; start += P::tile) {
            const auto live = std::min(P::tile, end - start);
            float next = p.maximum;
            for (unsigned s = 0; s < live; ++s) next = std::max(next, scores[start + s]);
            const auto scale = split_rescale(p.sum, p.maximum, next);
            std::vector<float> weights(live);
            for (unsigned s = 0; s < live; ++s) weights[s] = split_weight(scores[start + s], next);
            p.sum = split_add(scale, p.sum, butterfly_sum(weights));
            p.maximum = next;
            for (unsigned f = 0; f < dim; ++f) {
                float n = p.numerator[f] * scale;
                for (unsigned s = 0; s < live; ++s) n = split_add(weights[s], values[(start + s) * dim + f], n);
                p.numerator[f] = n;
            }
        }
    }
    float maximum = parts[0].maximum;
    for (const auto& p : parts) maximum = std::max(maximum, p.maximum);
    std::vector<float> weights(splits);
    for (unsigned s = 0; s < splits; ++s) weights[s] = split_weight(parts[s].maximum, maximum);
    std::vector<float> scaled(splits);
    for (unsigned s = 0; s < splits; ++s) scaled[s] = weights[s] * parts[s].sum;
    const float denominator = butterfly_sum(scaled);

    // Single pass: FP32 max, FP32 exp-sum and FP32 weighted chain (the unsplit order); FP64 reference.
    const float max32 = *std::max_element(scores.begin(), scores.end());
    float sum32 = 0.0F;
    for (const auto s : scores) sum32 += std::exp(s - max32);
    Errors e;
    for (unsigned f = 0; f < dim; ++f) {
        float numerator = 0.0F;
        for (unsigned s = 0; s < splits; ++s) numerator = split_add(weights[s], parts[s].numerator[f], numerator);
        const double grouped = static_cast<double>(numerator / denominator);
        float chain = 0.0F;
        double reference = 0.0, reference_sum = 0.0;
        for (unsigned i = 0; i < selected; ++i) {
            chain = std::fma(std::exp(scores[i] - max32), values[static_cast<std::size_t>(i) * dim + f], chain);
            const double w = std::exp(static_cast<double>(scores[i]) - static_cast<double>(max32));
            reference += w * static_cast<double>(values[static_cast<std::size_t>(i) * dim + f]);
            reference_sum += w;
        }
        reference /= reference_sum;
        e.grouped = std::max(e.grouped, std::abs(grouped - reference));
        e.single = std::max(e.single, std::abs(static_cast<double>(chain / sum32) - reference));
    }
    return e;
}
}  // namespace

int main() {
    try {
        plan_invariants();
        std::mt19937 rng(0x51534153U);
        Errors worst;
        unsigned cases = 0;
        for (const unsigned selected : {1U, 15U, 16U, 17U, 100U, 1031U, 2051U, 8195U})
            for (const unsigned rows : {1U, 2U, 4U, 8U})
                for (const float spread : {0.5F, 4.0F, 30.0F}) {
                    const auto splits = P::count(rows, 2U, selected);
                    const auto e = compare(selected, splits, 64U, rng, spread);
                    worst.grouped = std::max(worst.grouped, e.grouped);
                    worst.single = std::max(worst.single, e.single);
                    ++cases;
                }
        // Values are N(0, 1): the softmax average is O(1), FP32 rounding of a 8K-term chain stays far below 1e-5.
        constexpr double tolerance = 1.0e-5;
        require(worst.grouped <= tolerance, "grouped split-K merge exceeded the FP32 tolerance");
        require(worst.grouped <= 4.0 * worst.single + 1.0e-6, "grouped split-K is not within FP32 rounding of one pass");
        std::cout << "grouped split-K plan invariants ok; " << cases << " merge cases: max |merge - fp64| "
                  << worst.grouped << ", single-pass fp32 " << worst.single << " (limit " << tolerance << ")\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
