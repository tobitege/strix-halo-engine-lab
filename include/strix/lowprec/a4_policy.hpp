#pragma once
// W4A4 MoE expert activation policy (FAST class): the quality recipe a W4A4 expert GEMM consumes, declared per model
// in its TOML ([moe.a4_policy], validated by strix-model-gen) and projected here. Model-agnostic, host + device
// constexpr data; no kernel body. Home: shared (lowprec contract). Contract id: "moe-a4-policy-v1".
//
// Per projection (gate_up input = the normed hidden row; down input = the SwiGLU row):
//   rotation  0 | 32 | 64 | 128: orthonormal Sylvester Hadamard over consecutive blocks of that many inputs, applied to
//             the activation row online and to the weight columns at load (core/a4_tiles.hpp fwht128 for 128; EXL3
//             packs already store weights in the had128 basis, so 128 costs those packs nothing on the weight side).
//   group     16 | 32 | 64: activation scale group (consecutive rotated inputs of one row; core/iu4a4_rot.hpp kGroupA
//             = 32 is the integer-WMMA body today).
//   weight    amax | mse_clip: the load-time weight image rule (core/iu4a4_rot.hpp WeightRule; mse_clip = v2).
//   smooth    off | calibrated: per-channel smoothing s (SmoothQuant, alpha = smooth_alpha) of the projection input,
//             computed offline from calibration maxima (strix/weight/calib_moments.hpp files) and folded so that the
//             runtime never multiplies by s:
//               down:    h = silu(g) * u is linear in u, so u-row i of every expert is divided by s_i and down column
//                        i multiplied by s_i (both at load; per-column weight scales absorb the row scaling).
//               gate_up: the input is shared with the router and the shared expert, so the gain is NOT changed: the
//                        expert weights take W[:, j] * s_j at load and the A4 quantise prologue multiplies by 1 / s_j
//                        (one multiply per element, fused in the pass that already reads the row).
// Per layer: `a8_layers` keeps the listed (layer range, projection) at the A8 class (grouped A8 g32 operand) - the
// fallback for the most sensitive layers; every other MoE layer runs A4. EXACT never reads this policy.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::lowprec::a4 {

inline constexpr std::string_view kContract = "moe-a4-policy-v1";

enum class Projection : std::uint8_t { gate_up, down };
enum class ActClass : std::uint8_t { a4, a8 };
enum class WeightRule : std::uint8_t { amax, mse_clip };
enum class Smooth : std::uint8_t { off, calibrated };

struct ProjectionPolicy {
    std::uint16_t rotation = 128;  // 0, 32, 64, 128
    std::uint16_t group = 32;      // 16, 32, 64
    WeightRule weight = WeightRule::mse_clip;
    Smooth smooth = Smooth::off;
};

// Closed layer range [first, last] of one projection (or both) kept at A8.
struct LayerFallback {
    std::uint32_t first = 0, last = 0;
    bool gate_up = false, down = false;
};

inline constexpr std::size_t kMaxFallbacks = 16;

struct Policy {
    ProjectionPolicy gate_up{}, down{};
    float smooth_alpha = 0.5f;
    std::array<LayerFallback, kMaxFallbacks> fallback{};
    std::size_t fallbacks = 0;

    [[nodiscard]] constexpr const ProjectionPolicy& of(Projection p) const noexcept {
        return p == Projection::down ? down : gate_up;
    }
    [[nodiscard]] constexpr ActClass act_class(std::uint32_t layer, Projection p) const noexcept {
        for (std::size_t i = 0; i < fallbacks; ++i) {
            const auto& f = fallback[i];
            if (layer >= f.first && layer <= f.last && (p == Projection::down ? f.down : f.gate_up)) return ActClass::a8;
        }
        return ActClass::a4;
    }
};

[[nodiscard]] constexpr bool valid_rotation(std::int64_t v) noexcept { return v == 0 || v == 32 || v == 64 || v == 128; }
[[nodiscard]] constexpr bool valid_group(std::int64_t v) noexcept { return v == 16 || v == 32 || v == 64; }

[[nodiscard]] constexpr bool parse_weight(std::string_view w, WeightRule& out) noexcept {
    if (w == "amax") { out = WeightRule::amax; return true; }
    if (w == "mse_clip") { out = WeightRule::mse_clip; return true; }
    return false;
}
[[nodiscard]] constexpr bool parse_smooth(std::string_view w, Smooth& out) noexcept {
    if (w == "off") { out = Smooth::off; return true; }
    if (w == "calibrated") { out = Smooth::calibrated; return true; }
    return false;
}

// One fallback word: "L" or "L-M", then ":gate_up", ":down" or ":all". Returns false on any other text.
[[nodiscard]] constexpr bool parse_fallback(std::string_view w, LayerFallback& out) noexcept {
    const auto colon = w.find(':');
    if (colon == std::string_view::npos) return false;
    const auto range = w.substr(0, colon);
    const auto proj = w.substr(colon + 1);
    if (proj == "gate_up") { out.gate_up = true; out.down = false; }
    else if (proj == "down") { out.gate_up = false; out.down = true; }
    else if (proj == "all") { out.gate_up = true; out.down = true; }
    else return false;
    const auto number = [](std::string_view s, std::uint32_t& v) {
        if (s.empty() || s.size() > 6) return false;
        v = 0;
        for (const char c : s) {
            if (c < '0' || c > '9') return false;
            v = v * 10U + static_cast<std::uint32_t>(c - '0');
        }
        return true;
    };
    const auto dash = range.find('-');
    if (dash == std::string_view::npos) {
        if (!number(range, out.first)) return false;
        out.last = out.first;
        return true;
    }
    return number(range.substr(0, dash), out.first) && number(range.substr(dash + 1), out.last) && out.first <= out.last;
}

// Identity word of one projection's arithmetic (enters the promotion key): "h128.g32.mse_clip.s0" etc.
[[nodiscard]] constexpr std::array<char, 24> identity(const ProjectionPolicy& p) noexcept {
    std::array<char, 24> s{};
    std::size_t n = 0;
    const auto put = [&](std::uint32_t v) {
        char d[6]{};
        std::size_t k = 0;
        do { d[k++] = static_cast<char>('0' + v % 10U); v /= 10U; } while (v != 0U && k < 6);
        while (k) s[n++] = d[--k];
    };
    s[n++] = 'h'; put(p.rotation); s[n++] = '.';
    s[n++] = 'g'; put(p.group); s[n++] = '.';
    for (const char c : (p.weight == WeightRule::mse_clip ? std::string_view{"mse"} : std::string_view{"amax"})) s[n++] = c;
    s[n++] = '.'; s[n++] = 's'; s[n++] = p.smooth == Smooth::calibrated ? '1' : '0';
    return s;
}

// Projection of the generated constants (include/strix/model_data/<model>.hpp, namespace moe::a4_policy; the TOML
// was validated by strix-model-gen, so every word parses). Use STRIX_A4_POLICY(strix::model_data::<model>::moe).
template<std::size_t N>
consteval Policy make_policy(const std::int64_t (&rotation)[2], const std::int64_t (&group)[2], std::string_view weight,
                             std::string_view smooth_gate_up, std::string_view smooth_down, double alpha,
                             const std::string_view (&a8_layers)[N]) {
    static_assert(N <= kMaxFallbacks, "too many a8_layers ranges");
    Policy p{};
    p.gate_up.rotation = static_cast<std::uint16_t>(rotation[0]);
    p.down.rotation = static_cast<std::uint16_t>(rotation[1]);
    p.gate_up.group = static_cast<std::uint16_t>(group[0]);
    p.down.group = static_cast<std::uint16_t>(group[1]);
    if (!parse_weight(weight, p.gate_up.weight) || !parse_smooth(smooth_gate_up, p.gate_up.smooth) ||
        !parse_smooth(smooth_down, p.down.smooth))
        throw "invalid moe.a4_policy word";  // consteval: a compile error
    p.down.weight = p.gate_up.weight;
    p.smooth_alpha = static_cast<float>(alpha);
    for (const auto word : a8_layers) {
        if (!parse_fallback(word, p.fallback[p.fallbacks])) throw "invalid moe.a4_policy.a8_layers word";
        ++p.fallbacks;
    }
    return p;
}
#define STRIX_A4_POLICY(moe_ns)                                                                                    \
    ::strix::lowprec::a4::make_policy(moe_ns::a4_policy::rotation, moe_ns::a4_policy::group,                    \
                                      moe_ns::a4_policy::weight, moe_ns::a4_policy::smooth_gate_up,           \
                                      moe_ns::a4_policy::smooth_down, moe_ns::a4_policy::smooth_alpha,       \
                                      moe_ns::a4_policy::a8_layers)

// ---- offline smoothing rules (host; the loader applies them once, FP32, ascending channel order)
// s_j = max|x_j|^alpha / max|w_j|^(1 - alpha); 1 when either maximum is 0 or the result is not finite.
inline float smooth_factor(float act_max, float weight_max, float alpha) noexcept {
    if (!(act_max > 0.0f) || !(weight_max > 0.0f)) return 1.0f;
    const float s = std::pow(act_max, alpha) / std::pow(weight_max, 1.0f - alpha);
    return std::isfinite(s) && s > 0.0f ? s : 1.0f;
}

// Down smoothing fold of one expert, in place, FP32: up rows [inter][hidden] /= s_i, down [hidden][inter] col i *= s_i.
// h = silu(g) * u, so the SwiGLU row the down GEMM reads is h / s exactly up to the FP32 rounding of the two scalings.
inline void fold_down_smoothing(std::span<float> up_rows, std::span<float> down, std::span<const float> s,
                                std::size_t hidden) noexcept {
    const std::size_t inter = s.size();
    for (std::size_t i = 0; i < inter; ++i) {
        const float inv = 1.0f / s[i];
        for (std::size_t k = 0; k < hidden; ++k) up_rows[i * hidden + k] *= inv;
    }
    for (std::size_t n = 0; n < hidden; ++n)
        for (std::size_t i = 0; i < inter; ++i) down[n * inter + i] *= s[i];
}

// Gate/up smoothing, weight side ([rows][hidden], column j *= s_j); the activation side is the 1 / s_j prologue.
inline void fold_gate_up_smoothing(std::span<float> rows, std::span<const float> s) noexcept {
    const std::size_t hidden = s.size();
    for (std::size_t r = 0; r * hidden < rows.size(); ++r)
        for (std::size_t j = 0; j < hidden; ++j) rows[r * hidden + j] *= s[j];
}

}  // namespace strix::lowprec::a4
