#pragma once

#include "moe_expert_refit_fit.hpp"

namespace strix::moe_refit {

struct SeedError {
    double squared_error = 0.0, energy = 0.0;
};

// A power-of-two row factor normalizes the largest weight into (0.5, 1].
// The table steps are a quarter octave apart; each has eight integer zeros.
inline SeedError seed_expert(std::size_t columns, std::span<const float> reference,
                             std::span<std::uint8_t> codes, std::span<std::uint8_t> tags,
                             std::span<std::uint8_t> scales, std::span<std::uint8_t> table) {
    constexpr unsigned offsets = 8U, min_zero = 4U, max_zero = min_zero + offsets - 1U;
    constexpr unsigned steps = kEntries / offsets;
    std::array<float, steps> step{};
    std::array<Affine, kEntries> pairs{};
    for (unsigned s = 0; s < steps; ++s) {
        const auto ideal = std::exp2((static_cast<float>(s) - static_cast<float>(steps - 1U)) * 0.25F - 2.0F);
        std::uint16_t bits = 0;
        if (!half::encode_finite(ideal, bits)) throw std::logic_error("affine4 seed step overflow");
        step[s] = half::decode(bits);
        for (unsigned z = min_zero; z <= max_zero; ++z) {
            const unsigned tag = s * offsets + z - min_zero;
            auto* entry = table.data() + tag * 4U;
            store16(entry, bits);
            std::uint16_t bias = 0;
            if (!half::encode_finite(-static_cast<float>(z) * step[s], bias))
                throw std::logic_error("affine4 seed bias overflow");
            store16(entry + 2, bias);
            pairs[tag] = {step[s], half::decode(bias)};
        }
    }

    SeedError error;
    for (std::size_t row = 0; row < reference.size() / columns; ++row) {
        const auto weights = reference.subspan(row * columns, columns);
        const auto [low, high] = std::ranges::minmax(weights);
        const float peak = std::max(-low, high);
        int exponent = 0;
        const float fraction = std::frexp(peak, &exponent);
        const float normalized = peak == 0.0F ? 1.0F
            : std::ldexp(1.0F, std::max(-24, exponent - (fraction == 0.5F)));
        std::uint16_t factor = 0;
        if (!half::encode_finite(normalized, factor)) throw std::runtime_error("affine4 seed row factor overflow");
        store16(scales.data() + row * 2U, factor);
        const float scale = half::decode(factor);
        for (std::size_t col = 0; col < columns; col += kGroup) {
            const auto group = weights.subspan(col, kGroup);
            const auto [lo, hi] = std::ranges::minmax(group);
            const float need = std::max({(hi - lo) / 15.0F, -lo / static_cast<float>(max_zero),
                                        hi / static_cast<float>(15U - min_zero)}) / scale;
            auto s = static_cast<unsigned>(std::ranges::lower_bound(step, need) - step.begin());
            unsigned z = min_zero;
            for (; s < steps; ++s) {
                const float unit = step[s] * scale;
                const float first = std::max(static_cast<float>(min_zero), std::ceil(-lo / unit));
                const float last = std::min(static_cast<float>(max_zero), std::floor(15.0F - hi / unit));
                if (first > last) continue;
                z = static_cast<unsigned>(std::clamp(std::floor(7.5F - (hi + lo) / (2.0F * unit) + 0.5F),
                                                      first, last));
                break;
            }
            if (s == steps) throw std::logic_error("affine4 seed table does not cover row");
            const auto tag = s * offsets + z - min_zero;
            const auto pair = scale_by(pairs[tag], scale);
            const float reciprocal = 1.0F / pair.step;
            const std::size_t first = row * columns + col;
            tags[first / kGroup] = static_cast<std::uint8_t>(tag);
            for (std::size_t i = 0; i < kGroup; i += 2U) {
                unsigned packed = 0;
                for (std::size_t j = 0; j < 2U; ++j) {
                    const float value = group[i + j];
                    const auto code = static_cast<unsigned>(std::clamp(
                        (value - pair.bias) * reciprocal + 0.5F, 0.0F, 15.0F));
                    packed |= code << (4U * j);
                    const double delta = double{pair.value(code)} - value;
                    error.squared_error += delta * delta;
                    error.energy += double{value} * value;
                }
                codes[(first + i) / 2U] = static_cast<std::uint8_t>(packed);
            }
        }
    }
    return error;
}

}  // namespace strix::moe_refit
