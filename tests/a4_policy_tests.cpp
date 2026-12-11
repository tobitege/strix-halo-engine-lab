// Host tests of the W4A4 MoE activation policy (strix/lowprec/a4_policy.hpp): word parsing, the per-layer A8
// fallback, the identity word, and the down / gate_up smoothing folds (the folded product equals the original one).
#include "strix/lowprec/a4_policy.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/inkling2_mini.hpp"

#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

namespace a4 = strix::lowprec::a4;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

constexpr a4::Policy example() {
    a4::Policy p{};
    a4::LayerFallback f{};
    (void)a4::parse_fallback("0-2:all", f);
    p.fallback[p.fallbacks++] = f;
    (void)a4::parse_fallback("39:down", f);
    p.fallback[p.fallbacks++] = f;
    return p;
}
static_assert(example().act_class(1, a4::Projection::gate_up) == a4::ActClass::a8);
static_assert(example().act_class(39, a4::Projection::down) == a4::ActClass::a8);
static_assert(example().act_class(39, a4::Projection::gate_up) == a4::ActClass::a4);
static_assert(example().act_class(3, a4::Projection::down) == a4::ActClass::a4);

constexpr bool rejects(std::string_view w) {
    a4::LayerFallback f{};
    return !a4::parse_fallback(w, f);
}
static_assert(rejects("3") && rejects("3:up") && rejects("5-3:all") && rejects("a-3:all") && rejects(":all"));
static_assert(a4::valid_rotation(0) && a4::valid_rotation(128) && !a4::valid_rotation(256));
static_assert(a4::valid_group(32) && !a4::valid_group(128));

// The generated TOML constants project into a Policy at compile time.
constexpr auto kGlm = STRIX_A4_POLICY(strix::model_data::glm_5_3_flash::moe);
static_assert(kGlm.gate_up.rotation == 128 && kGlm.down.group == 32 && kGlm.fallbacks == 2);
static_assert(kGlm.act_class(3, a4::Projection::down) == a4::ActClass::a8);
static_assert(kGlm.act_class(4, a4::Projection::gate_up) == a4::ActClass::a4);
constexpr auto kInk = STRIX_A4_POLICY(strix::model_data::inkling2_mini::moe);
static_assert(kInk.act_class(21, a4::Projection::gate_up) == a4::ActClass::a8);
}  // namespace

int main() {
    {
        const auto id = a4::identity(a4::ProjectionPolicy{128, 32, a4::WeightRule::mse_clip, a4::Smooth::calibrated});
        check(std::string_view(id.data()) == "h128.g32.mse.s1", "identity word");
        const auto id0 = a4::identity(a4::ProjectionPolicy{0, 64, a4::WeightRule::amax, a4::Smooth::off});
        check(std::string_view(id0.data()) == "h0.g64.amax.s0", "identity word (no rotation)");
    }
    check(a4::smooth_factor(0.0f, 1.0f, 0.5f) == 1.0f, "zero activation max keeps 1");
    check(std::fabs(a4::smooth_factor(16.0f, 4.0f, 0.5f) - 2.0f) < 1e-6f, "sqrt(16) / sqrt(4)");
    {
        // down fold: y = down * (silu(g) * u) is unchanged when u rows are divided by s and down columns multiplied.
        const std::size_t hidden = 8, inter = 4;
        std::vector<float> x(hidden), up(inter * hidden), down(hidden * inter), s{0.5f, 2.0f, 4.0f, 1.0f};
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.25f * static_cast<float>(i) - 0.7f;
        for (std::size_t i = 0; i < up.size(); ++i) up[i] = 0.01f * static_cast<float>((i * 7) % 13) - 0.05f;
        for (std::size_t i = 0; i < down.size(); ++i) down[i] = 0.02f * static_cast<float>((i * 5) % 11) - 0.1f;
        const std::vector<float> gate(inter, 1.5f);
        const auto run = [&](const std::vector<float>& u_rows, const std::vector<float>& d) {
            std::vector<float> y(hidden, 0.0f);
            for (std::size_t i = 0; i < inter; ++i) {
                float u = 0.0f;
                for (std::size_t k = 0; k < hidden; ++k) u += u_rows[i * hidden + k] * x[k];
                const float h = gate[i] / (1.0f + std::exp(-gate[i])) * u;
                for (std::size_t n = 0; n < hidden; ++n) y[n] += d[n * inter + i] * h;
            }
            return y;
        };
        const auto before = run(up, down);
        a4::fold_down_smoothing(up, down, s, hidden);
        const auto after = run(up, down);
        float worst = 0.0f;
        for (std::size_t n = 0; n < hidden; ++n) worst = std::fmax(worst, std::fabs(before[n] - after[n]));
        check(worst < 1e-5f, "down fold keeps the product");
    }
    {
        std::vector<float> rows{1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> s{2.0f, 0.5f};
        a4::fold_gate_up_smoothing(rows, s);
        check(rows[0] == 2.0f && rows[1] == 1.0f && rows[2] == 6.0f && rows[3] == 2.0f, "gate_up weight fold");
    }
    std::printf("a4_policy_tests: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
