// Cost-model stage maps (pair::balance_map_wall): the per-step event model equals the balanced one when the stages
// are balanced, the chosen map is a valid world*v map that never predicts slower than the uniform map, and a
// 40-layer model with an attention layer every 4th (the Qwen4 pair shape) gets short first and last stages (fill and drain).
#include "strix/pair/regime.hpp"
#include "strix/pair/stage_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL %s\n", what.c_str()); }
}
bool near(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(b)); }

strix::pair::StageCostModel flat_model(std::uint32_t layers, double ms_per_row, double hop_ms_per_row) {
    strix::pair::StageCostModel model;
    model.layers.assign(layers, strix::pair::StageLayerCost{ms_per_row, 0.0});
    model.hop_ms_per_row = hop_ms_per_row;
    return model;
}

// 40 layers, attention every 4th layer: per-layer row cost, causal-pair cost on attention layers, head tail, step fixed
// cost and a 20,496 B/row frame at 4.58 GB/s (the data an engine declares from its receipts).
strix::pair::StageCostModel attention_every_4th() {
    strix::pair::StageCostModel model;
    model.layers.resize(40U);
    for (std::uint32_t layer = 0; layer < 40U; ++layer)
        model.layers[layer] = {0.0087, (layer + 1U) % 4U == 0U ? 1.66e-7 : 0.0};
    model.tail_ms = 22.0;
    model.step_fixed_ms = 2.0;
    model.hop_latency_ms = 2.0;
    model.hop_ms_per_row = 20496.0 / 4.58e6;
    return model;
}

void check_map(const strix::pair::StageMap& map, std::uint32_t layers, std::uint32_t v, std::uint32_t least, const std::string& what) {
    expect(map.layers() == layers && map.virtual_stages() == v && map.stages() == 2U * v, what + ": shape");
    for (std::uint32_t s = 0; s < map.stages(); ++s)
        expect(!map.cuts[s].half && map.cuts[s + 1U].layer >= map.cuts[s].layer + least, what + ": stage " + std::to_string(s) + " >= min layers");
}
}  // namespace

int main() try {
    using namespace strix::pair;
    {   // 1. The step form with constant steps is the balanced simulation (same arithmetic, exact).
        PipelineCost cost;
        cost.fixed_ms = 3.0; cost.ms_per_row = 0.25; cost.hop_latency_ms = 1.5; cost.hop_ms_per_row = 0.01;
        for (const bool one_link : {false, true})
            for (const std::uint32_t v : {1U, 2U, 3U})
                for (const std::uint64_t rows : {4096ULL, 8192ULL, 32768ULL}) {
                    cost.one_link = one_link;
                    const std::uint64_t chunks = rows / 1024U;
                    const double u = static_cast<double>(rows) / static_cast<double>(chunks);
                    const double t = (cost.fixed_ms + cost.ms_per_row * u) / static_cast<double>(2U * v);
                    const double hop = cost.hop_latency_ms + cost.hop_ms_per_row * u;
                    const double steps = interleaved_steps_wall_ms(chunks, v, [t](std::uint32_t, std::uint64_t) { return t; },
                        [hop](std::uint64_t) { return hop; }, one_link);
                    expect(steps == interleaved_wall_ms(rows, 1024U, v, cost), "step form == balanced form v=" + std::to_string(v) +
                        " rows=" + std::to_string(rows) + (one_link ? " one link" : " two links"));
                }
        expect(std::isinf(interleaved_steps_wall_ms(0U, 3U, [](std::uint32_t, std::uint64_t) { return 1.0; },
            [](std::uint64_t) { return 1.0; }, false)), "no window: refused");
    }
    {   // 2. A map of equal stages over equal layers costs what the balanced model says.
        const auto model = flat_model(12U, 1.0 / 12.0, 0.002);
        PipelineCost cost;
        cost.ms_per_row = 1.0; cost.hop_ms_per_row = 0.002;
        for (const std::uint32_t v : {1U, 2U, 3U}) {
            const auto map = uniform_stage_map(12U, v);
            expect(near(stage_map_wall_ms(map, model, 8192U, 1024U), interleaved_wall_ms(8192U, 1024U, v, cost), 1e-12),
                "equal stages == balanced model v=" + std::to_string(v));
        }
    }
    {   // 3. Never slower than the uniform map; valid shape; budget 0 (descent) is no worse than uniform either.
        const auto model = attention_every_4th();
        std::uint32_t attention = 0;
        for (std::uint32_t l = 0; l < 40U; ++l) attention += model.layers[l].ms_per_pair > 0.0 ? 1U : 0U;
        expect(attention == 10U && model.layers[3].ms_per_pair > 0.0 && model.layers[4].ms_per_pair == 0.0, "model: 10 attention layers");
        for (const std::uint64_t rows : {8192ULL, 32768ULL}) {
            const auto uniform = uniform_stage_map(40U, 3U);
            const auto best = balance_map_wall(model, rows, 2048U, 3U, [](std::uint32_t) { return true; });
            const auto descent = balance_map_wall(model, rows, 2048U, 3U, [](std::uint32_t) { return true; }, 4U, 2U, 0U);
            const auto u_ms = stage_map_wall_ms(uniform, model, rows, 2048U);
            const auto b_ms = stage_map_wall_ms(best, model, rows, 2048U);
            const auto d_ms = stage_map_wall_ms(descent, model, rows, 2048U);
            check_map(best, 40U, 3U, 4U, "attn4 exhaustive " + std::to_string(rows));
            check_map(descent, 40U, 3U, 4U, "attn4 descent " + std::to_string(rows));
            expect(b_ms <= u_ms && b_ms <= d_ms && d_ms <= u_ms, "attn4 " + std::to_string(rows) + ": best <= descent <= uniform");
            expect(best.cuts[1].layer < 6U && 40U - best.cuts[5].layer < 7U, "attn4 " + std::to_string(rows) + ": short first and last stages");
            std::printf("attn4 rows=%llu uniform %s %.1f ms -> %s %.1f ms (descent %s %.1f ms)\n", static_cast<unsigned long long>(rows),
                uniform.text().c_str(), u_ms, best.text().c_str(), b_ms, descent.text().c_str(), d_ms);
        }
        // The engine call: the v rule of default_stage_map, cuts from the costs; deterministic for both ranks.
        const auto a = default_stage_map(model, 8192U, 2048U), b = default_stage_map(model, 8192U, 2048U);
        expect(a.text() == b.text() && a.virtual_stages() == 3U, "default with costs: v = 3 at 4 windows, deterministic");
        expect(default_stage_map(model, 2048U, 2048U).text() == default_stage_map(40U, 1U).text(), "one window: the two-stage map");
        // max_windows (the Qwen pair default, 4): v = 3 with event-model cuts at 4 windows, v = 1 above.
        expect(default_stage_map(model, 8192U, 2048U, 3U, 4U, 2U, 4U).text() == a.text(), "max_windows 4: 4 windows keep the costed v = 3 map");
        expect(default_stage_map(model, 32768U, 2048U, 3U, 4U, 2U, 4U).text() == default_stage_map(40U, 1U).text(),
               "max_windows 4: 16 windows take the two-stage map");
        expect(default_stage_map(model, 32768U, 2048U).virtual_stages() == 3U, "no max_windows: 16 windows keep v = 3");
    }
    {   // 4. Legal cuts are respected; impossible shapes are refused.
        const auto model = flat_model(16U, 0.01, 0.001);
        const auto even = balance_map_wall(model, 8192U, 1024U, 2U, [](std::uint32_t layer) { return layer % 2U == 0U; });
        for (const auto& cut : even.cuts) expect(cut.layer % 2U == 0U, "legal: even cuts only");
        bool refused = false;
        try { (void)balance_map_wall(model, 8192U, 1024U, 3U, [](std::uint32_t) { return true; }, 6U); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "6 stages of >= 6 layers in 16 layers: refused");
    }
    {   // 5. Descent seed: when the balance seed breaks min_layers and the uniform cuts are illegal, the seed is the
        // feasible legal map nearest the uniform cuts (20 layers, v = 2, min 4, legal {1, 4, 8, 12}, budget 0).
        const auto model = flat_model(20U, 0.0, 0.0);
        const auto legal = [](std::uint32_t layer) { return layer == 1U || layer == 4U || layer == 8U || layer == 12U; };
        const auto map = balance_map_wall(model, 8192U, 1024U, 2U, legal, 4U, 2U, 0U);
        expect(map.text() == StageMap::parse("0,4,8,12,20", 20U).text(), "feasible legal seed instead of a refusal");
        // A directly built map is validated before the cost prefix sums index by its cuts.
        StageMap direct;
        direct.world = 2U;
        direct.cuts = {StageCut(0U), StageCut(12U), StageCut(6U), StageCut(16U), StageCut(20U)};
        bool refused = false;
        try { (void)stage_map_wall_ms(direct, model, 8192U, 1024U); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "descending cuts refused by the cost estimator");
    }
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("pair stage map wall tests: PASS\n");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL exception: %s\n", error.what());
    return 1;
}
