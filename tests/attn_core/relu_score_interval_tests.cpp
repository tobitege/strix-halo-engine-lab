#include "attn_core/relu_score_interval.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace ri = strix::attn_core::relu_interval;
using Features = std::array<float, ri::dimensions>;

struct Packed {
    ri::Vector data{};
    std::array<int, ri::dimensions> codes{};
};

Packed pack(const Features& features) {
    Packed packed;
    auto& info = packed.data;
    for (float x : features) info.maximum = std::max(info.maximum, std::abs(x));
    int exponent = 0;
    std::frexp(std::max(info.maximum, 0x1p-40F), &exponent);
    info.scale = std::ldexp(1.0F, exponent - 7);
    for (unsigned i = 0; i < features.size(); ++i) {
        const float x = features[i];
        const int code = std::clamp(static_cast<int>(std::nearbyint(x / info.scale)), -127, 127);
        packed.codes[i] = code;
        info.absolute_sum += std::abs(x);
        info.residual_sum += std::abs(x - static_cast<float>(code) * info.scale);
    }
    return packed;
}

float exact(const Features& query, const Features& key) {
    std::array<float, 32> tree{};
    for (unsigned i = 0; i < tree.size(); ++i)
        tree[i] = (query[i] * key[i] + query[i + 64U] * key[i + 64U]) +
                  (query[i + 32U] * key[i + 32U] + query[i + 96U] * key[i + 96U]);
    for (unsigned n = 16; n != 0; n /= 2)
        for (unsigned i = 0; i < n; ++i)
            tree[i] += tree[i + n];
    return std::max(0.0F, tree[0]);
}

bool verify() {
    std::mt19937 rng(633U);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    std::uniform_int_distribution<int> exponent(-85, 40);
    std::vector<std::uint32_t> bounds;
    std::vector<float> scores;
    for (unsigned sample = 0; sample < 8192U; ++sample) {
        Features q{}, k{};
        const int qe = sample % 2U == 0U ? 0 : exponent(rng);
        const int ke = sample % 2U == 0U ? 0 : exponent(rng);
        for (unsigned i = 0; i < q.size(); ++i) {
            q[i] = std::ldexp(value(rng), qe);
            k[i] = std::ldexp(value(rng), ke);
        }
        if (sample % 19U == 0U) k = {};
        const auto qp = pack(q);
        const auto kp = pack(k);
        int dot = 0;
        for (unsigned i = 0; i < q.size(); ++i) dot += qp.codes[i] * kp.codes[i];
        const auto range = ri::dot(dot, qp.data, kp.data);
        const float score = exact(q, k);
        const auto bits = ri::pack(std::bit_cast<std::uint32_t>(range.lower),
                                   std::bit_cast<std::uint32_t>(range.upper));
        const float lower = std::bit_cast<float>(ri::lower(bits) << 16U);
        const float upper = std::bit_cast<float>(ri::upper(bits) << 16U);
        if (score < lower || score > upper) return false;
        bounds.push_back(bits);
        scores.push_back(score);
    }
    std::vector<unsigned> lowers;
    for (const auto bits : bounds) lowers.push_back(ri::lower(bits));
    constexpr unsigned top = 512;
    std::nth_element(lowers.begin(), lowers.begin() + (top - 1U), lowers.end(), std::greater<>{});
    const unsigned cutoff = lowers[top - 1U];
    auto sorted = scores;
    std::nth_element(sorted.begin(), sorted.begin() + (top - 1U), sorted.end(), std::greater<>{});
    const float actual = sorted[top - 1U];
    unsigned pruned = 0;
    for (unsigned i = 0; i < scores.size(); ++i) {
        const bool rescored = ri::rescore(bounds[i], cutoff);
        if (scores[i] >= actual && !rescored) return false;
        pruned += static_cast<unsigned>(!rescored);
    }
    return pruned != 0 && ri::rescore(0x7f800000U, cutoff) && ri::rescore(0U, 0U);
}
} // namespace

int main() { return verify() ? EXIT_SUCCESS : EXIT_FAILURE; }
