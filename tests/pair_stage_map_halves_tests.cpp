// Half-layer cuts in the cost-model stage map (pair::balance_map_wall_halves) and stage costs from measured per-layer
// data (pair::stage_cost_from_layers): with no legal half cut the search returns the whole-layer map; a legal half cut
// is taken where it lowers the event-model wall (exhaustive and descent); a measured first-half share moves the price of
// a half cut; the converter refuses malformed calibration data.
#include "strix/pair/stage_map.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL %s\n", what.c_str()); }
}
using namespace strix::pair;

StageCostModel flat(std::uint32_t layers, double ms_per_row) {
    StageCostModel model;
    model.layers.assign(layers, StageLayerCost{ms_per_row, 0.0});
    return model;
}
// 40 layers, attention every 4th layer, a cheap tail (the measured shape: last layers ~13 against ~17.5 ms).
StageCostModel qwen_like() {
    StageCostModel model;
    model.layers.resize(40U);
    for (std::uint32_t l = 0; l < 40U; ++l) {
        model.layers[l].ms_per_row = l >= 36U ? 0.0064 : 0.0087;
        if ((l + 1U) % 4U == 0U) model.layers[l].ms_per_pair = 1.66e-7;
        model.layers[l].first_half_row_share = (l + 1U) % 4U == 0U ? 0.45 : 0.3;
    }
    model.tail_ms = 22.0;
    model.step_fixed_ms = 2.0;
    model.hop_latency_ms = 2.0;
    model.hop_ms_per_row = 20496.0 / 4.58e6;
    return model;
}
bool any_half(const StageMap& map) {
    for (const auto& cut : map.cuts) if (cut.half) return true;
    return false;
}
const auto all = [](std::uint32_t) { return true; };
const auto none = [](std::uint32_t) { return false; };
} // namespace

int main() try {
    {   // 1. No legal half cut: the halves search is the whole-layer search (same map, exhaustive and descent).
        for (const std::uint64_t rows : {8192ULL, 32768ULL}) {
            const auto model = qwen_like();
            for (const std::uint64_t budget : {std::uint64_t{1} << 16U, std::uint64_t{0}}) {
                const auto whole = balance_map_wall(model, rows, 2048U, 3U, all, 4U, 2U, budget);
                const auto halves = balance_map_wall_halves(model, rows, 2048U, 3U, all, none, 4U, 2U, budget);
                expect(whole.text() == halves.text() && !any_half(halves),
                       "no legal half: same map rows=" + std::to_string(rows) + " budget=" + std::to_string(budget));
            }
            expect(default_stage_map(model, rows, 2048U).text() == default_stage_map(model, rows, 2048U, 3U, 4U, 2U, 0U, {}).text(),
                   "default_stage_map: empty legal_half = incumbent");
        }
    }
    {   // 2. Five equal layers on two stages: whole cuts give 2 | 3; the half cut 2.5 balances them.
        const auto model = flat(5U, 0.01);
        for (const std::uint64_t budget : {std::uint64_t{1} << 16U, std::uint64_t{0}}) {
            const auto map = balance_map_wall_halves(model, 65536U, 1024U, 1U, all, all, 1U, 2U, budget);
            expect(map.text() == "0,2.5,5", "equal layers: half cut 2.5 (budget " + std::to_string(budget) + ") got " + map.text());
            const auto only3 = balance_map_wall_halves(model, 65536U, 1024U, 1U, all,
                [](std::uint32_t layer) { return layer == 3U; }, 1U, 2U, budget);
            expect(!only3.cuts[1].half || only3.cuts[1].layer == 3U, "half cut only where legal: " + only3.text());
            const auto whole = balance_map_wall(model, 65536U, 1024U, 1U, all, 1U, 2U, budget);
            expect(stage_map_wall_ms(map, model, 65536U, 1024U) < stage_map_wall_ms(whole, model, 65536U, 1024U),
                   "the half cut predicts a shorter wall than the best whole cut");
        }
    }
    {   // 3. The first-half share prices the half cut: 0.5 = the incumbent half-of-the-layer rule; 0.9 moves 0.4 of the
        // layer to stage A, so the same 2.5 map predicts a longer wall, and the search then prefers 1.5 or a whole cut.
        auto model = flat(5U, 0.01);
        const auto map = StageMap::parse("0,2.5,5", 5U);
        const double half = stage_map_wall_ms(map, model, 65536U, 1024U);
        for (auto& layer : model.layers) layer.first_half_row_share = 0.9;
        const double heavy = stage_map_wall_ms(map, model, 65536U, 1024U);
        expect(heavy > half, "share 0.9 makes stage A of 0,2.5,5 slower");
        // 2.5 stays the best cut (stage A 2.9 layers against 3 for the best whole cut), now priced heavier.
        const auto best = balance_map_wall_halves(model, 65536U, 1024U, 1U, all, all, 1U, 2U);
        const auto whole = balance_map_wall(model, 65536U, 1024U, 1U, all, 1U, 2U);
        expect(best.text() == "0,2.5,5" && stage_map_wall_ms(best, model, 65536U, 1024U) <
               stage_map_wall_ms(whole, model, 65536U, 1024U), "share 0.9: 2.5 still beats every whole cut, got " + best.text());
        for (auto& layer : model.layers) layer.first_half_row_share = 1.0;
        // Share 1.0: the half cut N.5 prices as the whole cut N + 1, so nothing beats the best whole cut.
        const auto full = balance_map_wall_halves(model, 65536U, 1024U, 1U, all, all, 1U, 2U);
        expect(stage_map_wall_ms(full, model, 65536U, 1024U) == stage_map_wall_ms(whole, model, 65536U, 1024U),
               "share 1.0: the half search equals the best whole cut, got " + full.text());
        model.layers[0].first_half_row_share = 1.5;
        bool refused = false;
        try { (void)stage_map_wall_ms(map, model, 65536U, 1024U); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "share outside [0, 1] refused");
    }
    {   // 4. Qwen-like 40 layers: the halves search is never worse than the whole search, and stays a valid map.
        const auto model = qwen_like();
        for (const std::uint64_t rows : {8192ULL, 32768ULL}) {
            const auto whole = balance_map_wall(model, rows, 2048U, 3U, all);
            const auto halves = balance_map_wall_halves(model, rows, 2048U, 3U, all, all);
            const auto descent = balance_map_wall_halves(model, rows, 2048U, 3U, all, all, 4U, 2U, 0U);
            const double w = stage_map_wall_ms(whole, model, rows, 2048U), h = stage_map_wall_ms(halves, model, rows, 2048U);
            const double d = stage_map_wall_ms(descent, model, rows, 2048U);
            const auto whole_descent = balance_map_wall(model, rows, 2048U, 3U, all, 4U, 2U, 0U);
            expect(h <= w && d <= stage_map_wall_ms(whole_descent, model, rows, 2048U),
                   "halves <= whole (exhaustive and descent) at rows " + std::to_string(rows));
            for (std::size_t k = 1; k < halves.cuts.size(); ++k)
                expect(halves.cuts[k].units() >= halves.cuts[k - 1U].units() + 8U, "stages of >= 4 layers");
            std::printf("qwen-like rows=%llu whole %s %.1f ms -> halves %s %.1f ms (descent %s %.1f ms)\n",
                static_cast<unsigned long long>(rows), whole.text().c_str(), w, halves.text().c_str(), h, descent.text().c_str(), d);
        }
        const auto a = default_stage_map(model, 8192U, 2048U, 3U, 4U, 2U, 4U, all);
        const auto b = default_stage_map(model, 8192U, 2048U, 3U, 4U, 2U, 4U, all);
        expect(a.text() == b.text() && a.virtual_stages() == 3U, "default with half cuts: deterministic, v = 3 at 4 windows");
        // The default map never plans a cut the stage executor refuses (it runs whole-layer stages today).
        for (const auto& cut : a.cuts) expect(!cut.half || stage_maps_run_half_cuts, "default map: half cuts only when executed");
        if (!stage_maps_run_half_cuts)
            expect(a.text() == default_stage_map(model, 8192U, 2048U, 3U, 4U, 2U, 4U).text(), "default map: whole-layer stages");
        expect(default_stage_map(model, 32768U, 2048U, 3U, 4U, 2U, 4U, all).virtual_stages() == 1U,
               "max_windows rule unchanged with half cuts");
    }
    {   // 5. stage_cost_from_layers: measured data in, shares from the sub-block costs, malformed data refused.
        const std::vector<double> rows{0.008, 0.009, 0.010, 0.0}, first{0.004, 0.0027, 0.010, 0.0}, pairs{0.0, 0.0, 0.0, 2e-7};
        const auto model = stage_cost_from_layers(rows, first, pairs, 22.0, 1.5, 0.004);
        expect(model.layers.size() == 4U && model.layers[0].first_half_row_share == 0.5 &&
               std::fabs(model.layers[1].first_half_row_share - 0.3) < 1e-12 && model.layers[2].first_half_row_share == 1.0 &&
               model.layers[3].first_half_row_share == 0.5 && model.layers[3].ms_per_pair == 2e-7 &&
               model.layers[3].first_half_pair_share == 1.0 && model.tail_ms == 22.0 && model.hop_latency_ms == 1.5 &&
               model.hop_ms_per_row == 0.004, "converter fields");
        const auto plain = stage_cost_from_layers(rows, {}, {}, 0.0, 0.0, 0.0);
        expect(plain.layers[1].first_half_row_share == 0.5 && plain.layers[1].ms_per_pair == 0.0, "no split: half rule");
        const auto refuses = [](auto&& call) {
            try { call(); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const std::vector<double> bad_first{0.009, 0.0, 0.0, 0.0}, short_first{0.001}, negative{-1.0, 0.0, 0.0, 0.0};
        expect(refuses([&] { (void)stage_cost_from_layers(rows, bad_first, {}, 0.0, 0.0, 0.0); }), "first > layer refused");
        expect(refuses([&] { (void)stage_cost_from_layers(rows, short_first, {}, 0.0, 0.0, 0.0); }), "size mismatch refused");
        expect(refuses([&] { (void)stage_cost_from_layers(negative, {}, {}, 0.0, 0.0, 0.0); }), "negative cost refused");
        expect(refuses([&] { (void)stage_cost_from_layers(rows, {}, {}, std::nan(""), 0.0, 0.0); }), "NaN tail refused");
        expect(refuses([&] { (void)stage_cost_from_layers({}, {}, {}, 0.0, 0.0, 0.0); }), "empty refused");
    }
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("pair stage map halves tests: PASS\n");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL exception: %s\n", error.what());
    return 1;
}
