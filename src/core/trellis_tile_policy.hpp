#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::core::trellis_tile {

inline constexpr int kOff = -1;
inline constexpr int kAuto = -2;

inline int parse(std::string_view value, const char* control) {
    if (value == "off") return kOff;
    if (value == "auto") return kAuto;
    if (!value.empty()) {
        int config = kOff;
        const char* const end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, config);
        if (result.ec == std::errc{} && result.ptr == end && config >= 0) return config;
    }
    throw std::invalid_argument(std::string(control) + " expects off, auto or a nonnegative tile index");
}

// The KV policy chooses a physical GEMM configuration. The GEMM's K partition
// policy remains a function of the original operation and its full row count.
constexpr int select(std::size_t rows, int mode) {
    if (mode != kAuto) return mode;
    return rows >= 2048 ? 1 : 7;
}

struct Arms {
    int a;
    int b;
};

inline Arms parse_arms(std::string_view value, const char* control) {
    const auto comma = value.find(',');
    const Arms arms = comma == std::string_view::npos
        ? Arms{kOff, parse(value, control)}
        : Arms{parse(value.substr(0, comma), control), parse(value.substr(comma + 1), control)};
    if (arms.a == arms.b) throw std::invalid_argument(std::string(control) + " needs two distinct tile modes");
    return arms;
}

// A/B evidence is local to one prefill. Every requested K/V operation must
// supply the requested configuration, with at least one pair exercising it.
struct Witness {
    std::uint64_t requested = 0;
    std::uint64_t applied = 0;

    void observe(int config, int k, int v) {
        ++requested;
        if (config == k && config == v) ++applied;
    }

    [[nodiscard]] bool verifies(int mode, Witness after) const {
        if (mode == kOff) return after.requested == requested;
        return after.requested > requested && after.applied - applied == after.requested - requested;
    }
};

} // namespace strix::core::trellis_tile
