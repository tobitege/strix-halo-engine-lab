#pragma once

#include "strix/model_description.hpp"
#include "strix/serve/api.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::serve {

// A deployment-supplied default has precedence. ApiService still applies explicit request fields.
inline void apply_model_sampling_defaults(ApiConfig& config, const model_description::ModelDescription& model) {
    const auto apply_real = [&](std::optional<double>& target, const char* key, double minimum, double maximum,
                                bool open_minimum = false) {
        if (target) return;
        const auto* value = model.find(key);
        if (!value) return;
        double parsed = std::numeric_limits<double>::quiet_NaN();
        if (const auto* real = std::get_if<double>(&value->data)) parsed = *real;
        else if (const auto* integer = std::get_if<std::int64_t>(&value->data)) parsed = static_cast<double>(*integer);
        if (!std::isfinite(parsed) || parsed < minimum || parsed > maximum || (open_minimum && parsed == minimum))
            throw std::invalid_argument(std::string("invalid model ") + key);
        target = parsed;
    };
    apply_real(config.default_temperature, "sampling.temperature", 0.0, config.maximum_temperature);
    apply_real(config.default_top_p, "sampling.top_p", 0.0, 1.0, true);
    apply_real(config.default_min_p, "sampling.min_p", 0.0, std::nextafter(1.0, 0.0));
    if (!config.default_top_k) {
        if (const auto* value = model.find("sampling.top_k")) {
            const auto* integer = std::get_if<std::int64_t>(&value->data);
            if (!integer || *integer < 0 || *integer > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("invalid model sampling.top_k");
            config.default_top_k = static_cast<std::uint32_t>(*integer);
        }
    }
}

} // namespace strix::serve
