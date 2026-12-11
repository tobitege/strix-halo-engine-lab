#include "moe_core/grouped_dispatch.hpp"
#include "grouped_w4a4_profiles.hpp"

#include <array>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>

namespace p = strix::profile;
namespace mp = strix::profile::moe_prefill;
namespace w4 = strix::moe_core::grouped_w4a4;

namespace {

int failures = 0;

void check(bool result, const mp::Band& band, std::string_view what) {
    if (result) return;
    std::fprintf(stderr, "%.*s: %.*s\n", static_cast<int>(band.id.size()), band.id.data(),
                 static_cast<int>(what.size()), what.data());
    ++failures;
}

p::LadderArms arms_for(const p::Regime& regime, std::string_view backend, std::string_view pack) {
    auto scoped = regime;
    scoped.promotion_execution = {};
    p::LadderArms arms = p::ladder_arms(std::span(&mp::lever, 1U), {}, scoped,
        [](const p::Lever&, unsigned) { return p::Status::set; }, p::NoExplicitSetting{}, false);
    const auto product = std::string(regime.device) + "|fixture|cu40|mem1024|clk1000|" + std::string(backend) + "1|drv1";
    arms.promotion_execution = p::ladder_promotion_execution(
        {backend, product, {regime.context, 32768, regime.lanes, 2048, 2048, 1, 0, 0},
         "engine-settings=fixture", {pack, "cli", 1}});
    return arms;
}

constexpr std::string_view kPack =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
constexpr std::string_view kOtherPack =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

p::LadderRow sealed_fixture(const mp::Band& band, std::string_view reference) {
    return {.lever = mp::kLever, .value = mp::word(band.operand), .tier = p::Name::fast,
            .phase = p::Phase::prefill, .device = band.device,
            .min_context = band.first, .max_context = band.last, .min_lanes = 1U, .max_lanes = 1U,
            .speedup = 1.2, .noise = 0.02, .receipt = band.id, .over = reference,
            .identity = mp::identity(band.operand), .band_bound = true,
            .band_evidence = {{band.first, band.last}, {band.first, band.last}, band.id},
            .promotion = band.id};
}

void edges(const mp::Band& band) {
    const std::span candidates(&band, 1U);
    const std::array bound{band.operand};
    const auto backend = band.operand == mp::Operand::nvfp4 ? "cuda" : "hip";
    p::Regime regime{p::Phase::prefill, band.first, 1U, band.device};
    const auto reference = arms_for(regime, backend, kPack).promotion_over(p::Name::fast, mp::kLever,
                                                                            mp::word(band.operand));
    auto receipt = sealed_fixture(band, reference);
    for (const auto tokens : {band.first - 1U, band.first, band.last, band.last + 1U}) {
        regime.context = tokens;
        const auto arms = arms_for(regime, backend, kPack);
        regime.promotion_execution = arms.promotion_execution;
        const bool inside = tokens >= band.first && tokens <= band.last;
        const auto choose = [&](p::Name tier, std::string_view request, std::span<const p::LadderRow> rows) {
            return mp::resolve(tier, request, regime, arms, candidates, bound, rows);
        };
        check(choose(p::Name::fast, {}, {}).operand == mp::Operand::incumbent, band,
              "production candidate needs a receipt");
        const auto probe = choose(p::Name::fast, band.id, {});
        check(probe.operand == (inside ? band.operand : mp::Operand::incumbent) && probe.probe == inside,
              band, "probe band edges");
        for (const auto tier : {p::Name::fast, p::Name::turbo}) {
            const auto result = choose(tier, {}, std::span(&receipt, 1U));
            check(result.operand == (inside ? band.operand : mp::Operand::incumbent) && !result.probe,
                  band, "sealed FAST/TURBO band edges");
            check(choose(tier, mp::kOff, std::span(&receipt, 1U)).operand == mp::Operand::incumbent, band,
                  "off restores incumbent");
        }
        for (const auto tier : {p::Name::standard, p::Name::quality})
            check(choose(tier, band.id, std::span(&receipt, 1U)).operand == mp::Operand::incumbent, band,
                  "reference tier excludes even a forced sealed candidate");
        regime.promotion_execution = {};
    }

    regime.context = band.first;
    const auto other_pack = arms_for(regime, backend, kOtherPack);
    regime.promotion_execution = other_pack.promotion_execution;
    check(mp::resolve(p::Name::fast, {}, regime, other_pack, candidates, bound, std::span(&receipt, 1U)).operand ==
          mp::Operand::incumbent, band, "sealed band cannot cross packs");
    regime.phase = p::Phase::decode;
    check(mp::resolve(p::Name::fast, band.id, regime, other_pack, candidates, bound, {}).operand == mp::Operand::incumbent,
          band, "decode excluded");
    regime.phase = p::Phase::prefill;
    regime.lanes = 2U;
    check(mp::resolve(p::Name::fast, band.id, regime, other_pack, candidates, bound, {}).operand == mp::Operand::incumbent,
          band, "other lane count excluded");
    regime.lanes = 1U;
    check(mp::resolve(p::Name::fast, band.id, regime, other_pack, candidates, {}, {}).operand == mp::Operand::incumbent,
          band, "binding required");
    regime.device = "unqualified";
    check(mp::resolve(p::Name::fast, band.id, regime, other_pack, candidates, bound, {}).operand == mp::Operand::incumbent,
          band, "other architecture excluded");
}

void best_wins() {
    const auto& hip = w4::kQwenPrefill[1];
    const auto& a8 = w4::kQwenPrefill[2];
    p::Regime regime{p::Phase::prefill, hip.first, 1U, hip.device};
    const auto arms = arms_for(regime, "hip", kPack);
    regime.promotion_execution = arms.promotion_execution;
    const std::array bound{hip.operand, a8.operand};
    const auto hip_ref = arms.promotion_over(p::Name::fast, mp::kLever, mp::word(hip.operand));
    const auto a8_ref = arms.promotion_over(p::Name::fast, mp::kLever, mp::word(a8.operand));
    std::array rows{sealed_fixture(hip, hip_ref), sealed_fixture(a8, a8_ref)};
    rows[1].speedup = 1.3;
    check(mp::resolve(p::Name::fast, {}, regime, arms, w4::kQwenPrefill, bound, rows).operand == a8.operand,
          a8, "the fastest sealed route wins");
    rows[1].speedup = 1.01;
    check(mp::resolve(p::Name::fast, {}, regime, arms, w4::kQwenPrefill, bound, rows).operand == hip.operand,
          a8, "a win inside noise cannot apply");
    rows[0].promotion = {};
    check(mp::resolve(p::Name::fast, {}, regime, arms, w4::kQwenPrefill, bound, rows).operand == mp::Operand::incumbent,
          hip, "unsealed receipt cannot apply");
}

struct MatrixConfig {
    static constexpr unsigned layers = 1U, experts = 1U, hidden = 128U, intermediate = 128U;
    static constexpr strix::weight::microscaled::MatrixFormat format(unsigned) {
        return strix::weight::microscaled::MatrixFormat::nvfp4;
    }
    struct Activation {
        static constexpr float gate_cap = 4.F, up_cap = 25.F;
    };
};

struct Cuda {
    static void launch_w4a4();
};

struct Hip {
    static void launch_iu4a4();
};

void dispatch_binding() {
    namespace gd = strix::moe_core::grouped_dispatch;
    using strix::moe_core::grouped_iu4a4::LayerImages;
    using strix::weight::microscaled::PackedMatrix;
    alignas(16) std::array<std::uint8_t, 16> addresses{};
    const auto* base = addresses.data();
    const std::array weights{gd::ExpertWeights{PackedMatrix{base, base, 256U, 128U},
                                               PackedMatrix{base, base, 128U, 128U}}};
    const auto& cuda = w4::kQwenPrefill[0];
    const auto& hip = w4::kQwenPrefill[1];
    const LayerImages rotated{};
    const auto for_cuda = mp::Selection{cuda.operand, cuda.id, true, 0.0};
    const auto for_hip = mp::Selection{hip.operand, hip.id, true, 0.0};
    const auto nvfp4 = gd::bind_prefill_operands<MatrixConfig, Cuda>(for_cuda, 0U, weights);
    check(nvfp4 && nvfp4->activations == w4::Activations::nvfp4 && !nvfp4->iu4.images, cuda,
          "CUDA dispatch accepts an admitted NVFP4 bank");
    const auto iu4 = gd::bind_prefill_operands<MatrixConfig, Hip>(for_hip, 0U, weights, &rotated);
    check(iu4 && iu4->activations == w4::Activations::bf16 && iu4->iu4.images == &rotated, hip,
          "HIP dispatch uses the prepared IU4 trait");
    check(!gd::bind_prefill_operands<MatrixConfig, Cuda>(for_cuda, 0U, {}), cuda, "expert bank required");
    check(!gd::bind_prefill_operands<MatrixConfig, Hip>(for_hip, 0U, weights), hip, "rotated image required");
    check(!gd::bind_prefill_operands<MatrixConfig, Hip>(for_cuda, 0U, weights, &rotated), cuda, "wrong backend");
    check(!gd::bind_prefill_operands<MatrixConfig, Cuda>(for_hip, 0U, weights, &rotated), hip, "wrong backend");
}

} // namespace

int main() {
    const std::array<std::span<const mp::Band>, 5U> models{
        w4::kQwenPrefill, w4::kDs41Prefill, w4::kMiniMaxPrefill, w4::kGlmPrefill, w4::kHy4Prefill};
    for (const auto model : models)
        for (const auto& band : model) edges(band);
    best_wins();
    dispatch_binding();
    if (failures == 0) std::puts("moe-prefill-profile: five models, band edges and seal scope PASS");
    return failures == 0 ? 0 : 1;
}
