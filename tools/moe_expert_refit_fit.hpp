#pragma once

#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::moe_refit {

namespace fp = weight::scalar_float;
namespace half = weight::ieee_half;
inline constexpr auto kGroup = weight::microscaled::kAffine4BlockColumns;
inline constexpr auto kEntries = weight::microscaled::kAffine4TableBytes / (2U * sizeof(std::uint16_t));

struct Affine {
    float step, bias;

    [[nodiscard]] float value(unsigned code) const {
        return fp::bf16_round(std::fma(static_cast<float>(code), step, bias));
    }
};

inline std::uint16_t load16(const std::uint8_t* bytes) {
    return static_cast<std::uint16_t>(bytes[0] | (std::uint16_t{bytes[1]} << 8U));
}

inline void store16(std::uint8_t* bytes, std::uint16_t bits) {
    bytes[0] = static_cast<std::uint8_t>(bits);
    bytes[1] = static_cast<std::uint8_t>(bits >> 8U);
}

inline Affine scale_by(Affine pair, float row_scale) {
    return {pair.step * row_scale, pair.bias * row_scale};
}

struct NormalEquations {
    double mass = 0, x = 0, xx = 0, y = 0, xy = 0;

    void add(double w, double code, double target) {
        mass += w;
        x += w * code;
        xx += w * code * code;
        y += w * target;
        xy += w * code * target;
    }

    [[nodiscard]] Affine solve(float prior_step) const {
        if (mass == 0) return {prior_step, 0.0F};
        const double mean = x / mass;
        const double variance = xx - x * mean;
        const double step = variance > xx * 1e-12
            ? std::max(0.0, (xy - y * mean) / variance) : std::max(0.0, double{prior_step});
        return {static_cast<float>(step), static_cast<float>(y / mass - step * mean)};
    }
};

// One expert in the stored row order. All byte ranges come from the validated slab geometry.
class ExpertImage {
public:
    ExpertImage(std::size_t rows, std::size_t columns, std::span<std::uint8_t> codes,
                std::span<std::uint8_t> groups, std::span<const std::uint8_t> row_scales,
                std::span<std::uint8_t> table)
        : columns_(columns), codes_(codes), tags_(groups), table_(table), row_scales_(rows) {
        for (std::size_t row = 0; row < rows; ++row) {
            row_scales_[row] = half::decode(load16(row_scales.data() + row * 2U));
            if (!std::isfinite(row_scales_[row])) throw std::runtime_error("nonfinite affine4 row factor");
        }
        for (std::size_t tag = 0; tag < kEntries; ++tag) {
            const auto* entry = table_.data() + tag * 4U;
            factors_[tag] = {half::decode(load16(entry)), half::decode(load16(entry + 2U))};
            if (!std::isfinite(factors_[tag].step) || !std::isfinite(factors_[tag].bias))
                throw std::runtime_error("nonfinite affine4 table");
        }
    }

    [[nodiscard]] double score(std::span<const float> reference, std::span<const double> moments) const {
        double score = 0.0;
        for (std::size_t group = 0; group < tags_.size(); ++group) {
            const auto first = group * kGroup;
            const auto pair = scale_by(factors_[tags_[group]], row_scales_[first / columns_]);
            score += group_error(first, pair, reference, moments);
        }
        return score;
    }

    void fit(std::span<const float> reference, std::span<const double> moments, unsigned sweeps) {
        for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
            const bool factors_changed = fit_table(reference, moments);
            const bool groups_changed = fit_groups(reference, moments);
            if (!factors_changed && !groups_changed) break;
        }
    }

private:
    using Codes = std::array<unsigned, kGroup>;
    using Factors = std::array<Affine, kEntries>;

    [[nodiscard]] unsigned code(std::size_t offset) const {
        return (codes_[offset / 2U] >> (4U * (offset % 2U))) & 15U;
    }

    static double error(float value, float reference, double moment) {
        const double delta = double{value} - reference;
        return moment * delta * delta;
    }

    [[nodiscard]] double group_error(std::size_t first, Affine pair, std::span<const float> reference,
                                     std::span<const double> moments) const {
        double sum = 0;
        for (std::size_t j = 0; j < kGroup; ++j)
            sum += error(pair.value(code(first + j)), reference[first + j], moments[(first % columns_) + j]);
        return sum;
    }

    bool fit_table(std::span<const float> reference, std::span<const double> moments) {
        std::array<NormalEquations, kEntries> equations{};
        for (std::size_t group = 0; group < tags_.size(); ++group) {
            const auto first = group * kGroup;
            const double scale = row_scales_[first / columns_];
            if (scale == 0.0) continue;
            auto& fit = equations[tags_[group]];
            for (std::size_t j = 0; j < kGroup; ++j) {
                const double moment = moments[(first % columns_) + j];
                fit.add(moment * scale * scale, code(first + j), reference[first + j] / scale);
            }
        }

        Factors proposed = factors_;
        std::array<std::array<std::uint16_t, 2>, kEntries> bits{};
        std::array<bool, kEntries> check{};
        for (std::size_t tag = 0; tag < kEntries; ++tag) {
            if (equations[tag].mass == 0.0) continue;
            const auto pair = equations[tag].solve(factors_[tag].step);
            auto& [s, b] = bits[tag];
            if (!half::encode_finite(pair.step, s) || !half::encode_finite(pair.bias, b)) continue;
            proposed[tag] = {half::decode(s), half::decode(b)};
            const auto* entry = table_.data() + tag * 4U;
            check[tag] = s != load16(entry) || b != load16(entry + 2U);
        }

        std::array<double, kEntries> savings{};
        for (std::size_t group = 0; group < tags_.size(); ++group) {
            const auto tag = tags_[group];
            if (!check[tag]) continue;
            const auto first = group * kGroup;
            const float scale = row_scales_[first / columns_];
            savings[tag] += group_error(first, scale_by(factors_[tag], scale), reference, moments)
                          - group_error(first, scale_by(proposed[tag], scale), reference, moments);
        }
        bool changed = false;
        for (std::size_t tag = 0; tag < kEntries; ++tag) {
            if (!(savings[tag] > 0.0)) continue;
            auto* entry = table_.data() + tag * 4U;
            const auto [s, b] = bits[tag];
            store16(entry, s);
            store16(entry + 2U, b);
            factors_[tag] = proposed[tag];
            changed = true;
        }
        return changed;
    }

    double assign(std::size_t first, Affine pair, std::span<const float> reference,
                  std::span<const double> moments, Codes& out) const {
        double score = 0;
        const double inv_step = pair.step == 0.0F ? 0.0 : 1.0 / pair.step;
        const auto column = first % columns_;
        for (std::size_t j = 0; j < kGroup; ++j) {
            const float target = reference[first + j];
            const double moment = moments[column + j];
            const unsigned incumbent = code(first + j);
            out[j] = incumbent;
            if (moment == 0.0) continue;
            double distance = error(pair.value(incumbent), target, moment);
            if (pair.step != 0.0F) {
                const double ideal = (double{target} - pair.bias) * inv_step;
                const auto lower = static_cast<unsigned>(std::clamp(ideal, 0.0, 15.0));
                for (const auto q : {lower, std::min(lower + 1U, 15U)}) {
                    if (q == incumbent) continue;
                    const double candidate = error(pair.value(q), target, moment);
                    if (candidate < distance) {
                        distance = candidate;
                        out[j] = q;
                    }
                }
            }
            score += distance;
        }
        return score;
    }

    bool fit_groups(std::span<const float> reference, std::span<const double> moments) {
        std::array<std::uint8_t, kEntries> order{};
        for (std::size_t tag = 0; tag < kEntries; ++tag) order[tag] = static_cast<std::uint8_t>(tag);
        std::ranges::stable_sort(order, {}, [this](std::uint8_t tag) { return factors_[tag].step; });
        bool changed = false;
        for (std::size_t group = 0; group < tags_.size(); ++group) {
            const auto first = group * kGroup;
            const float scale = row_scales_[first / columns_];
            if (!(scale > 0.0F)) continue;
            const auto old_tag = tags_[group];
            auto best_tag = old_tag;
            const auto current = scale_by(factors_[old_tag], scale);
            const auto initial = group_error(first, current, reference, moments);
            double best = initial;
            Codes best_codes{};
            const auto consider = [&](std::uint8_t tag) {
                Codes trial{};
                const auto score = assign(first, scale_by(factors_[tag], scale),
                                          reference, moments, trial);
                if (score < best) {
                    best = score;
                    best_tag = tag;
                    best_codes = trial;
                }
            };
            consider(old_tag);

            // Estimate an untied affine pair from the current codes. The closest slopes
            // provide a small shortlist; accept a new tag only after exact decoded scoring.
            NormalEquations group_fit;
            for (std::size_t j = 0; j < kGroup; ++j)
                group_fit.add(moments[(first % columns_) + j], code(first + j), reference[first + j] / double{scale});
            if (group_fit.mass == 0.0) continue;
            const auto target = group_fit.solve(factors_[old_tag].step);
            const auto at = std::ranges::lower_bound(order, target.step, {},
                                                      [this](std::uint8_t tag) { return factors_[tag].step; });
            const auto index = static_cast<std::size_t>(at - order.begin());
            std::uint8_t neighbor = old_tag;
            double nearest = std::numeric_limits<double>::infinity();
            for (std::size_t i = index - std::min(index, std::size_t{2}); i < std::min(kEntries, index + 2U); ++i) {
                const auto tag = order[i];
                if (tag == old_tag) continue;
                const double ds = double{factors_[tag].step} - target.step;
                const double db = double{factors_[tag].bias} - target.bias;
                const double distance = group_fit.xx * ds * ds + 2.0 * group_fit.x * ds * db + group_fit.mass * db * db;
                if (distance < nearest) {
                    neighbor = tag;
                    nearest = distance;
                }
            }
            if (neighbor != old_tag) consider(neighbor);
            if (!(best < initial)) continue;
            for (std::size_t j = 0; j < kGroup; j += 2U)
                codes_[(first + j) / 2U] = static_cast<std::uint8_t>(best_codes[j] | (best_codes[j + 1U] << 4U));
            tags_[group] = best_tag;
            changed = true;
        }
        return changed;
    }

    std::size_t columns_;
    std::span<std::uint8_t> codes_, tags_, table_;
    std::vector<float> row_scales_;
    Factors factors_{};
};

}  // namespace strix::moe_refit
