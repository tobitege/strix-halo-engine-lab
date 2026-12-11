#include "attn_core/eager_selected_split_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace strix::attn_core::eager_selected;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Partial {
    float maximum = -std::numeric_limits<float>::infinity();
    float sum = 0.0F;
    float value = 0.0F;
};

float compare(unsigned count, bool rising) {
    std::vector<float> scores(count), values(count);
    for (unsigned i = 0; i < count; ++i) {
        scores[i] = rising ? -120.0F + 240.0F * static_cast<float>(i) / static_cast<float>(count) :
            std::sin(static_cast<float>(i)) * 14.0F;
        if (rising && count > 64U && i < count / 4U)
            scores[i] = -std::numeric_limits<float>::infinity();
        values[i] = std::cos(static_cast<float>(i) * 0.713F);
    }
    const auto splits = SplitK::count(count);
    std::array<Partial, SplitK::max_splits> partials{};
    for (unsigned split = 0; split < splits; ++split) {
        auto& p = partials[split];
        const auto end = SplitK::boundary(count, splits, split + 1U);
        for (auto begin = SplitK::boundary(count, splits, split); begin < end;) {
            const auto next = std::min(end, begin + SplitK::tile);
            float max = p.maximum;
            for (auto i = begin; i < next; ++i) max = std::max(max, scores[i]);
            const auto scale = split_rescale(p.sum, p.maximum, max);
            p.value *= scale;
            p.sum *= scale;
            p.maximum = max;
            for (auto i = begin; i < next; ++i) {
                const auto weight = split_weight(scores[i], max);
                p.sum += weight;
                p.value = split_add(weight, values[i], p.value);
            }
            begin = next;
        }
    }
    float max = partials[0].maximum;
    for (unsigned split = 1; split < splits; ++split) max = std::max(max, partials[split].maximum);
    float sum = 0.0F, value = 0.0F;
    for (unsigned split = 0; split < splits; ++split) {
        const auto& p = partials[split];
        const auto weight = split_weight(p.maximum, max);
        sum = split_add(weight, p.sum, sum);
        value = split_add(weight, p.value, value);
    }
    const double reference_max = *std::max_element(scores.begin(), scores.end());
    double reference_sum = 0.0, reference_value = 0.0;
    for (unsigned i = 0; i < count; ++i) {
        const double weight = std::exp(static_cast<double>(scores[i]) - reference_max);
        reference_sum += weight;
        reference_value += weight * values[i];
    }
    return static_cast<float>(std::abs(static_cast<double>(value / sum) - reference_value / reference_sum));
}
}  // namespace

int main() {
    try {
        static_assert(SplitK::count(0U) == 0U && SplitK::count(1U) == 1U);
        static_assert(SplitK::count(32U) == 1U && SplitK::count(33U) == 2U);
        static_assert(SplitK::count(2048U) == 8U && SplitK::count(32768U) == 8U);
        static_assert(live_score_blocks(24U, 31U) == 744U);
        static_assert(live_score_blocks(24U, 0U) == 0U);
        static_assert(live_score_blocks(1U << 31U, 2U) == (1ULL << 32U));
        static_assert(graph_score_slots(1024U, 2051U) == 1024U && graph_score_slots(32768U, 2051U) == 2051U);
        static_assert(SplitK::fits(2048U, 2051U, 256U));
        static_assert(!SplitK::fits(0U, 2051U, 256U) && !SplitK::fits(2052U, 2051U, 256U));
        static_assert(!SplitK::fits(200U, 200U, 256U) && !SplitK::fits(200U, 2051U, 255U));
        for (unsigned n = 1U; n <= 32768U; ++n) {
            const auto splits = SplitK::count(n);
            require(SplitK::boundary(n, splits, 0U) == 0U, "first split begins at zero");
            require(SplitK::boundary(n, splits, splits) == n, "last split ends at the live count");
            for (unsigned i = 0; i < splits; ++i)
                require(SplitK::boundary(n, splits, i) < SplitK::boundary(n, splits, i + 1U), "empty split workgroup");
        }
        float error = 0.0F;
        for (const auto count : {1U, 31U, 32U, 33U, 224U, 225U, 257U, 2048U, 2051U, 8192U, 32768U})
            for (const bool rising : {false, true}) error = std::max(error, compare(count, rising));
        // FP32 online state and merge, versus a single FP64 max/sum pass, for values bounded by one.
        constexpr float tolerance = 2.0e-5F;
        require(error <= tolerance, "split softmax exceeded the host absolute tolerance");
        std::cout << "split softmax max absolute error " << error << " (limit " << tolerance << ")\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
