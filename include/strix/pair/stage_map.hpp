#pragma once
// A StageMap cuts the layers into world*v stages, with stage s on rank s % world. StagePipes runs one two-slot
// Pipe per directed link, from the owner of stage s to the owner of stage s + 1. Each pipe needs its own ordered
// duplex stream for frames and ACKs. Frame and execution order come from regime.hpp.
// Wire v4 adds [43] boundary and [44] StageMap FNV-1a. A two-rank map with one stage per rank uses wire v3.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "strix/pair/pipe.hpp"
#include "strix/pair/regime.hpp"

namespace strix::pair {
struct StageMap {
    std::vector<StageCut> cuts;     // world*v + 1 entries, front 0, back = layers (half cuts allowed inside)
    unsigned world = 2U;
    std::uint32_t stages() const noexcept { return cuts.empty() ? 0U : static_cast<std::uint32_t>(cuts.size() - 1U); }
    std::uint32_t virtual_stages() const noexcept { return world == 0U ? 0U : stages() / world; }
    std::uint32_t layers() const noexcept { return cuts.empty() ? 0U : cuts.back().layer; }
    unsigned owner(std::uint32_t stage) const noexcept { return stage % world; }
    std::uint64_t wire_version() const noexcept { return stages() == 2U ? 3U : 4U; }
    // Stage that owns the sequence state of `layer` (a half cut leaves the cut layer's state with the earlier stage).
    std::uint32_t stage_of(std::uint32_t layer) const {
        for (std::uint32_t s = 0; s < stages(); ++s)
            if (layer < cuts[s + 1U].state_begin()) return s;
        throw std::out_of_range("pair stage map: layer outside the model");
    }
    bool owns(unsigned rank, std::uint32_t layer) const { return owner(stage_of(layer)) == rank; }
    // Contiguous [begin, end) layer runs whose sequence state `rank` owns, in layer order (one run per owned stage
    // when the stages of a rank are not adjacent): what a rank hands off after a layer-pipelined prefill.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> state_runs(unsigned rank) const {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
        for (std::uint32_t layer = 0; layer < layers(); ++layer) {
            if (!owns(rank, layer)) continue;
            if (!runs.empty() && runs.back().second == layer) ++runs.back().second;
            else runs.emplace_back(layer, layer + 1U);
        }
        return runs;
    }
    std::string text() const {
        std::string out;
        for (const auto& cut : cuts) out += (out.empty() ? "" : ",") + cut.text();
        return out;
    }
    std::uint64_t fnv() const noexcept {
        std::uint64_t hash = 1469598103934665603ULL;
        for (const char ch : text()) hash = (hash ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
        if (world != 2U)
            for (unsigned byte = 0; byte < 4U; ++byte)
                hash = (hash ^ ((world >> (8U * byte)) & 0xffU)) * 1099511628211ULL;
        return hash;
    }
    static StageMap parse(std::string_view text, std::uint32_t layers, unsigned world = 2U) {
        StageMap map;
        map.world = world;
        while (!text.empty()) {
            const auto comma = text.find(',');
            map.cuts.push_back(StageCut::parse(text.substr(0, comma)));
            text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1U);
        }
        map.validate(layers);
        return map;
    }
    static StageMap single(StageCut cut, std::uint32_t layers) {   // v = 1, today's [0,cut) | [cut,L)
        StageMap map{{StageCut(0U), cut, StageCut(layers)}};
        map.validate(layers);
        return map;
    }
    void validate(std::uint32_t layers) const {
        if (world < 2U || stages() < world || stages() % world != 0U)
            throw std::invalid_argument("pair stage map needs world*v + 1 cuts");
        if (cuts.front() != StageCut(0U) || cuts.back() != StageCut(layers)) throw std::invalid_argument("pair stage map must span 0..layers");
        for (std::size_t i = 1; i < cuts.size(); ++i)
            if (cuts[i].units() <= cuts[i - 1U].units()) throw std::invalid_argument("pair stage map cuts must ascend");
    }
};

// Whole-layer cuts minimising the slowest of the world*v stages (`tail_ms` lands on the last one, e.g. the head);
// `legal(layer)` is the engine's cut rule. Ties keep the earliest cuts.
inline StageMap balance_map(std::span<const double> layer_ms, double tail_ms, std::uint32_t v,
    const std::function<bool(std::uint32_t)>& legal, unsigned world = 2U) {
    const auto layers = static_cast<std::uint32_t>(layer_ms.size());
    if (world < 2U || v == 0U || v > layers / world)
        throw std::invalid_argument("pair stage map: invalid world or more stages than layers");
    const std::uint32_t stages = world * v;
    std::vector<double> prefix(layers + 1U, 0.0);
    for (std::uint32_t l = 0; l < layers; ++l) prefix[l + 1U] = prefix[l] + layer_ms[l];
    const auto stage_ms = [&](std::uint32_t a, std::uint32_t b) { return prefix[b] - prefix[a] + (b == layers ? tail_ms : 0.0); };
    constexpr double inf = std::numeric_limits<double>::infinity();
    // best[k][e]: slowest stage of the first k stages ending at layer e; from[k][e]: start of stage k - 1.
    std::vector<std::vector<double>> best(stages + 1U, std::vector<double>(layers + 1U, inf));
    std::vector<std::vector<std::uint32_t>> from(stages + 1U, std::vector<std::uint32_t>(layers + 1U, 0U));
    best[0][0] = 0.0;
    for (std::uint32_t k = 1; k <= stages; ++k)
        for (std::uint32_t e = k; e <= layers; ++e) {
            if (e != layers && (k == stages || !legal(e))) continue;
            for (std::uint32_t a = k - 1U; a < e; ++a) {
                if (best[k - 1U][a] == inf) continue;
                const double worst = std::max(best[k - 1U][a], stage_ms(a, e));
                if (worst < best[k][e]) { best[k][e] = worst; from[k][e] = a; }
            }
        }
    if (best[stages][layers] == inf) throw std::invalid_argument("pair stage map: no legal cuts");
    StageMap map;
    map.world = world;
    map.cuts.assign(stages + 1U, StageCut(0U));
    for (std::uint32_t k = stages, e = layers; k > 0U; e = from[k][e], --k) map.cuts[k] = StageCut(e);
    map.validate(layers);
    return map;
}

// Exactly v stages per rank over uniform layer costs (balance_map: whole-layer cuts, ties keep the earliest cuts).
// An explicit v (identity emulation, a named virtual-stage count) uses this; v = 0 or more stages than layers is refused.
[[nodiscard]] inline StageMap uniform_stage_map(std::uint32_t layers, std::uint32_t v, unsigned world = 2U) {
    const std::vector<double> uniform(layers, 1.0);
    return balance_map(uniform, 0.0, v, [](std::uint32_t) { return true; }, world);
}

// Default stage map when the deployment names none: v stages per rank, with whole-layer cuts from balance_map over
// uniform layer costs. Fill and drain cost one stage, with world*(v-1) extra seam hops per window. Measured on two
// ranks (Hy4 42 layers, 2048-row
// windows, bitwise equal to v = 1): v = 3 beats v = 1 by 13-17 % at 4 windows (8K) and 4 % at 16 (32K). One window has
// nothing to overlap: v = 1. v is lowered until every stage holds at least `min_layers` layers.
// `max_windows` (0: no limit) bounds where interleaving pays: it saves about one window of fill/drain per prompt but
// moves 2v-1 seams per window instead of one, so past some window count the extra link time wins. Measured Qwen4 UD
// (k-pf2run, two Strix over usb4, 2048-row windows): v=3 -11 % EXACT / -5 % TURBO at 4 windows, +5 % TURBO / tie
// EXACT at 16.
[[nodiscard]] inline StageMap default_stage_map(std::uint32_t layers, std::uint64_t windows, std::uint32_t v = 3U,
                                                std::uint32_t min_layers = 4U, unsigned world = 2U,
                                                std::uint64_t max_windows = 0U) {
    if (world < 2U || layers < world) throw std::invalid_argument("pair stage map: a layer pipeline needs at least one layer per rank");
    if (windows < 2U || (max_windows != 0U && windows > max_windows)) v = 1U;
    v = std::min(v, layers / world / std::max(min_layers, 1U));
    return uniform_stage_map(layers, std::max(v, 1U), world);
}

// Prefill cost of one layer for one window, as engine data from its receipts: ms_per_row x window rows + ms_per_pair x
// the window's causal query/key pairs (regime.hpp causal_pairs; the attention layers carry it).
struct StageLayerCost {
    double ms_per_row = 0.0;
    double ms_per_pair = 0.0;
    // Share of the layer's row / pair cost that runs before its half-layer seam (the attention sub-block), in [0, 1].
    // 0.5 prices a half cut as half of its layer (the incumbent rule when the engine has not measured the split).
    double first_half_row_share = 0.5;
    double first_half_pair_share = 0.5;
};
// Costs of a layer pipeline per (stage, window) step, so the cuts follow the event model (regime.hpp
// interleaved_steps_wall_ms: fill, drain, two-slot pipes, rank loads) instead of the slowest stage alone: the per-layer
// costs, a prelude on stage 0 (an input block before layer 0), a tail on the last stage's last window (the head of the
// terminal row), a fixed cost per step (seam copy in and out) and the link time of one frame.
struct StageCostModel {
    std::vector<StageLayerCost> layers;
    StageLayerCost prelude;
    double tail_ms = 0.0;
    double step_fixed_ms = 0.0;
    double hop_latency_ms = 0.0;
    double hop_ms_per_row = 0.0;
    bool one_link = false;
};

// Predicted wall of `map` for a prompt of `rows` in windows of `chunk` rows (the last window holds the remainder).
// A half cut splits its layer's cost at the layer's first-half shares (0.5: in two). +inf for a shape the event model
// refuses.
[[nodiscard]] inline double stage_map_wall_ms(const StageMap& map, const StageCostModel& model, std::uint64_t rows,
    std::uint32_t chunk, std::uint32_t group = stage_group_chunks) {
    const auto layers = static_cast<std::uint32_t>(model.layers.size());
    if (map.layers() != layers || map.world < 2U || map.stages() % map.world != 0U)
        throw std::invalid_argument("pair stage cost: the map and the cost model differ in layers");
    map.validate(layers);  // a directly built map: span and ascending cuts before the prefix sums index by them
    if (rows == 0U || chunk == 0U) throw std::invalid_argument("pair stage cost: empty prompt or window");
    // Prefix sums in half-layer units: a stage [a, b) costs row_ms[b] - row_ms[a] per row, pair_ms[b] - pair_ms[a] per pair.
    std::vector<double> row_ms(2U * layers + 1U, 0.0), pair_ms(2U * layers + 1U, 0.0);
    for (std::uint32_t unit = 0; unit < 2U * layers; ++unit) {
        const auto& layer = model.layers[unit / 2U];
        const bool first = unit % 2U == 0U;
        if (!(layer.first_half_row_share >= 0.0 && layer.first_half_row_share <= 1.0) ||
            !(layer.first_half_pair_share >= 0.0 && layer.first_half_pair_share <= 1.0))
            throw std::invalid_argument("pair stage cost: a first-half share lies outside [0, 1]");
        row_ms[unit + 1U] = row_ms[unit] + layer.ms_per_row * (first ? layer.first_half_row_share : 1.0 - layer.first_half_row_share);
        pair_ms[unit + 1U] = pair_ms[unit] + layer.ms_per_pair * (first ? layer.first_half_pair_share : 1.0 - layer.first_half_pair_share);
    }
    const std::uint64_t chunks = rows / chunk + (rows % chunk != 0U);
    const auto window = [&](std::uint64_t c) { return std::min<std::uint64_t>(chunk, rows - c * chunk); };
    const std::uint32_t last = map.stages() - 1U;
    const auto step = [&](std::uint32_t s, std::uint64_t c) {
        const auto a = static_cast<std::size_t>(map.cuts[s].units()), b = static_cast<std::size_t>(map.cuts[s + 1U].units());
        const auto n = static_cast<double>(window(c));
        const double pairs = causal_pairs(c * chunk, window(c));
        double ms = model.step_fixed_ms + (row_ms[b] - row_ms[a]) * n + (pair_ms[b] - pair_ms[a]) * pairs;
        if (s == 0U) ms += model.prelude.ms_per_row * n + model.prelude.ms_per_pair * pairs;
        if (s == last && c + 1U == chunks) ms += model.tail_ms;
        return ms;
    };
    const auto hop = [&](std::uint64_t c) { return model.hop_latency_ms + model.hop_ms_per_row * static_cast<double>(window(c)); };
    return interleaved_steps_wall_ms(chunks, map.virtual_stages(), step, hop, model.one_link, group, map.world);
}

// The half-cut rule of an engine without half cuts (one named type, so the half search instantiates its whole-layer
// seed once).
struct NoHalfCut {
    constexpr bool operator()(std::uint32_t) const noexcept { return false; }
};

// Cuts of world*v stages (each at least `min_layers` layers, every inner cut legal) with the smallest
// stage_map_wall_ms, searched in half-layer units: a whole cut at layer c where `legal(c)`, a half cut inside layer c
// (after its first sub-block, StageCut{c, true}) where `legal_half(c)`. Exhaustive while the candidate count stays
// within `budget` (ties keep the earliest cuts); above it, a descent from the balance_map cuts that moves one inner cut
// by one layer (and, where half cuts are legal, by half a layer) at a time while the wall drops. With no legal half cut
// the candidates, their order and the result are those of the whole-layer search.
// Scheduling only: every layer still sees the same windows in prompt order, so the bits do not depend on the map.
template <class Legal, class LegalHalf>
[[nodiscard]] StageMap balance_map_wall_halves(const StageCostModel& model, std::uint64_t rows, std::uint32_t chunk,
    std::uint32_t v, Legal&& legal, LegalHalf&& legal_half, std::uint32_t min_layers = 4U, unsigned world = 2U,
    std::uint64_t budget = std::uint64_t{1} << 16U) {
    const auto layers = static_cast<std::uint32_t>(model.layers.size());
    const std::uint32_t least = std::max(min_layers, 1U);
    if (world < 2U || v == 0U || static_cast<std::uint64_t>(world) * v * least > layers)
        throw std::invalid_argument("pair stage map: invalid world or more stages than layers");
    const std::uint32_t stages = world * v;
    const std::uint32_t units = 2U * layers, span = 2U * least;
    const auto cut_of = [](std::uint32_t unit) { return StageCut(unit / 2U, unit % 2U != 0U); };
    const auto legal_unit = [&](std::uint32_t unit) {
        return unit % 2U == 0U ? static_cast<bool>(legal(unit / 2U)) : static_cast<bool>(legal_half(unit / 2U));
    };
    // Sizes in std::size_t: stages <= layers (checked above), so stages + 1 never wraps and the last index exists.
    const std::size_t count = static_cast<std::size_t>(stages) + 1U;
    StageMap map;
    map.world = world;
    map.cuts.assign(count, StageCut(0U));
    map.cuts[count - 1U] = StageCut(layers);
    const auto wall_of = [&](const std::vector<std::uint32_t>& cuts) {
        for (std::uint32_t k = 1; k < stages; ++k) map.cuts[k] = cut_of(cuts[k]);
        return stage_map_wall_ms(map, model, rows, chunk);
    };
    // ways[k][e]: candidate cut sequences for stages k.. when stage k starts at unit e (saturating).
    std::vector<std::vector<double>> ways(count, std::vector<double>(static_cast<std::size_t>(units) + 1U, 0.0));
    ways[stages][units] = 1.0;
    for (std::uint32_t k = stages; k-- > 0U;)
        for (std::uint32_t e = 0; e <= units; ++e) {
            if (k != 0U && (e == 0U || !legal_unit(e))) continue;
            if (k == 0U && e != 0U) continue;
            double total = 0.0;
            for (std::uint32_t f = e + span; f <= units; ++f)
                if ((k + 1U == stages) == (f == units)) total += ways[k + 1U][f];
            ways[k][e] = std::min(total, 1e18);
        }
    if (ways[0][0] == 0.0) throw std::invalid_argument("pair stage map: no legal cuts");
    std::vector<std::uint32_t> cuts(count, 0U), best;
    cuts[count - 1U] = units;
    double best_ms = std::numeric_limits<double>::infinity();
    const auto offer = [&](const std::vector<std::uint32_t>& candidate) {
        const double ms = wall_of(candidate);
        if (ms < best_ms) { best_ms = ms; best = candidate; return true; }
        return false;
    };
    if (ways[0][0] <= static_cast<double>(budget)) {
        // Depth-first in ascending cut order: the first of equal walls (the earliest cuts) is kept.
        const std::function<void(std::uint32_t)> visit = [&](std::uint32_t k) {
            if (k == stages) { offer(cuts); return; }
            for (std::uint32_t f = cuts[k - 1U] + span; f + span * (stages - k) <= units; ++f)
                if (ways[k][f] > 0.0) { cuts[k] = f; visit(k + 1U); }
        };
        visit(1U);
    } else {
        // Seed: with a legal half cut, the best whole-layer map (this search without half cuts), so the result is never
        // slower than the whole-layer search. Else the slowest-stage balance of one average window (balance_map, whole
        // cuts), or the uniform cuts when that seed leaves a stage under `min_layers`. Then single-cut moves while the
        // wall drops.
        bool halves = false;
        for (std::uint32_t l = 0; l < layers && !halves; ++l) halves = static_cast<bool>(legal_half(l));
        if (halves) {
            const auto whole = balance_map_wall_halves(model, rows, chunk, v, legal, NoHalfCut{}, min_layers, world, budget);
            for (std::uint32_t k = 0; k <= stages; ++k) cuts[k] = static_cast<std::uint32_t>(whole.cuts[k].units());
        } else {
        std::vector<double> weight(layers);
        const auto window = static_cast<double>(std::min<std::uint64_t>(chunk, rows));
        const double past = static_cast<double>(rows) / 2.0;
        for (std::uint32_t l = 0; l < layers; ++l)
            weight[l] = (model.layers[l].ms_per_row + model.layers[l].ms_per_pair * past) * window;
        auto seed = balance_map(weight, model.tail_ms, v, std::function<bool(std::uint32_t)>(legal), world);
        for (std::uint32_t k = 0; k <= stages; ++k) cuts[k] = static_cast<std::uint32_t>(seed.cuts[k].units());
        bool feasible = true;
        for (std::uint32_t k = 1; k <= stages; ++k)
            feasible = feasible && cuts[k] >= cuts[k - 1U] + span && (k == stages || ways[k][cuts[k]] > 0.0);
        if (!feasible) {
            // The balance seed leaves a stage under `min_layers` or uses an illegal cut: take, cut by cut, the legal
            // unit nearest the uniform target from which the remaining stages still complete (ways > 0). Equals the
            // uniform cuts whenever those are legal; never refuses a shape that has a legal map (ways[0][0] > 0).
            const auto uniform = uniform_stage_map(layers, v, world);
            for (std::uint32_t k = 1; k < stages; ++k) {
                const auto target = static_cast<std::uint32_t>(uniform.cuts[k].units());
                std::uint32_t pick = 0U;
                for (std::uint32_t f = cuts[k - 1U] + span; f + span * (stages - k) <= units; ++f)
                    if (ways[k][f] > 0.0 && (pick == 0U || (f > target ? f - target : target - f) <
                                                           (pick > target ? pick - target : target - pick)))
                        pick = f;
                if (pick == 0U) throw std::logic_error("pair stage map: feasible seed construction failed");
                cuts[k] = pick;
            }
        }
        }
        offer(cuts);
        for (bool improved = true; improved;) {
            improved = false;
            auto from = best;
            for (std::uint32_t k = 1; k < stages; ++k)
                for (const int step : {-2, -1, 1, 2}) {   // units: -1 / +1 reach a half cut (or leave one)
                    auto candidate = from;
                    candidate[k] = static_cast<std::uint32_t>(static_cast<int>(candidate[k]) + step);
                    if (candidate[k] < candidate[k - 1U] + span || candidate[k] + span > candidate[k + 1U] ||
                        !legal_unit(candidate[k]))
                        continue;
                    improved |= offer(candidate);
                }
        }
    }
    if (best.empty()) throw std::invalid_argument("pair stage map: no candidate completes the event model");
    for (std::uint32_t k = 1; k < stages; ++k) map.cuts[k] = cut_of(best[k]);
    map.validate(layers);
    return map;
}

// Whole-layer cuts only (`legal(layer)` is the engine's cut rule): balance_map_wall_halves with no legal half cut.
template <class Legal>
[[nodiscard]] StageMap balance_map_wall(const StageCostModel& model, std::uint64_t rows, std::uint32_t chunk, std::uint32_t v,
    Legal&& legal, std::uint32_t min_layers = 4U, unsigned world = 2U, std::uint64_t budget = std::uint64_t{1} << 16U) {
    return balance_map_wall_halves(model, rows, chunk, v, legal, NoHalfCut{}, min_layers, world, budget);
}

// The interleaved stage executor (layer_pipeline.hpp check_stage_map) runs whole-layer stages: a half cut splits a
// layer inside the engine and is not a layer range. Until it runs them, the default map offers no half cut (a planned
// half cut would be refused at the first stage step); balance_map_wall_halves stays the search for that executor.
inline constexpr bool stage_maps_run_half_cuts = false;

// Default stage map from engine costs: the default_stage_map v rule (v = 1 for one window, stages of at least
// `min_layers`), cuts by balance_map_wall for this prompt and window. `legal_half(layer)` (empty: none) admits a half
// cut inside that layer when the stage executor runs half cuts (stage_maps_run_half_cuts); give it only with measured
// first-half shares in `model` (an unmeasured split prices a half cut as half of its layer).
[[nodiscard]] inline StageMap default_stage_map(const StageCostModel& model, std::uint64_t rows, std::uint32_t chunk,
    std::uint32_t v = 3U, std::uint32_t min_layers = 4U, unsigned world = 2U, std::uint64_t max_windows = 0U,
    const std::function<bool(std::uint32_t)>& legal_half = {}) {
    const auto layers = static_cast<std::uint32_t>(model.layers.size());
    const std::uint64_t windows = chunk == 0U ? 1U : rows / chunk + (rows % chunk != 0U);
    const auto shape = default_stage_map(layers, windows, v, min_layers, world, max_windows);
    if (shape.virtual_stages() <= 1U) return shape;
    if (!legal_half || !stage_maps_run_half_cuts)
        return balance_map_wall(model, rows, chunk, shape.virtual_stages(), [](std::uint32_t) { return true; }, min_layers, world);
    return balance_map_wall_halves(model, rows, chunk, shape.virtual_stages(), [](std::uint32_t) { return true; },
        legal_half, min_layers, world);
}

// Stage costs from an engine's measured per-layer prefill costs (calibration data, never compiled constants):
// `ms_per_row[l]` per window row of layer l, `first_half_ms_per_row[l]` its part before the half-layer seam (empty: no
// measured split, half cuts priced at half), `ms_per_pair[l]` per causal query/key pair (empty: none), the terminal
// head per row of the last window, and the measured frame hop (latency + per row).
[[nodiscard]] inline StageCostModel stage_cost_from_layers(std::span<const double> ms_per_row,
    std::span<const double> first_half_ms_per_row, std::span<const double> ms_per_pair, double tail_ms,
    double hop_latency_ms, double hop_ms_per_row, bool one_link = false) {
    const auto finite = [](double value) { return std::isfinite(value) && value >= 0.0; };
    if (ms_per_row.empty()) throw std::invalid_argument("pair stage cost: no layer costs");
    if ((!first_half_ms_per_row.empty() && first_half_ms_per_row.size() != ms_per_row.size()) ||
        (!ms_per_pair.empty() && ms_per_pair.size() != ms_per_row.size()))
        throw std::invalid_argument("pair stage cost: sub-block or pair costs differ from the layer count");
    if (!finite(tail_ms) || !finite(hop_latency_ms) || !finite(hop_ms_per_row))
        throw std::invalid_argument("pair stage cost: tail and hop costs must be finite and nonnegative");
    StageCostModel model;
    model.layers.resize(ms_per_row.size());
    for (std::size_t l = 0; l < ms_per_row.size(); ++l) {
        auto& layer = model.layers[l];
        layer.ms_per_row = ms_per_row[l];
        if (!finite(layer.ms_per_row)) throw std::invalid_argument("pair stage cost: layer costs must be finite and nonnegative");
        if (!ms_per_pair.empty()) {
            layer.ms_per_pair = ms_per_pair[l];
            if (!finite(layer.ms_per_pair)) throw std::invalid_argument("pair stage cost: pair costs must be finite and nonnegative");
            layer.first_half_pair_share = 1.0;   // causal pairs are attention work, before the half seam
        }
        if (!first_half_ms_per_row.empty()) {
            const double first = first_half_ms_per_row[l];
            if (!finite(first) || first > layer.ms_per_row)
                throw std::invalid_argument("pair stage cost: a first sub-block costs more than its layer");
            layer.first_half_row_share = layer.ms_per_row > 0.0 ? first / layer.ms_per_row : 0.5;
        }
    }
    model.tail_ms = tail_ms;
    model.hop_latency_ms = hop_latency_ms;
    model.hop_ms_per_row = hop_ms_per_row;
    model.one_link = one_link;
    return model;
}

// Measured pipeline cost as a function of the prompt length n: one window of u rows costs
// fixed_ms + (ms_per_row + ms_per_row_per_position x n) x u over all stages (attention grows with context),
// and every stage boundary sends one frame of hop_latency_ms + hop_ms_per_row x u (copies out and in, fence, link), on
// one link per direction or, with `one_link`, one shared link (regime.hpp interleaved_wall_ms).
// Engines declare it as data from their receipts; `at(n)` is the regime.hpp cost of that prompt.
// The one-node alternative (single_ms_per_row + single_ms_per_row_per_position x n per prompt row, the same pack on one
// node from its own receipt) makes the 1-vs-N choice a verified comparison: the pipeline is planned only when it beats
// that wall (by a declared measured min_gain, default 0). Without it (0) the plan still pipelines but reports the choice as unproven.
struct LayerPipeCost {
    double fixed_ms = 0.0;
    double ms_per_row = 0.0;
    double ms_per_row_per_position = 0.0;
    double hop_latency_ms = 0.0;
    double hop_ms_per_row = 0.0;
    bool one_link = false;
    double single_ms_per_row = 0.0;
    double single_ms_per_row_per_position = 0.0;
    double min_gain = 0.0;   // declared measured margin only; default 0 (no gain bar)
    [[nodiscard]] PipelineCost at(std::uint64_t rows) const {
        PipelineCost cost;
        cost.fixed_ms = fixed_ms;
        cost.ms_per_row = ms_per_row + ms_per_row_per_position * static_cast<double>(rows);
        cost.hop_latency_ms = hop_latency_ms;
        cost.hop_ms_per_row = hop_ms_per_row;
        cost.one_link = one_link;
        cost.single_ms_per_row = single_ms_per_row + single_ms_per_row_per_position * static_cast<double>(rows);
        cost.min_gain = min_gain;
        return cost;
    }
};
struct StagePlan {
    PipelineChoice choice;  // chunk = rows per window (0: no window shorter than the prompt), virtual_stages = v
    StageMap map;           // world*v stages (one stage per rank when v = 1)
};
// Rows per window AND stages per rank of a layer pipeline from the prompt length, the per-layer cost and the
// link cost, instead of fixed constants: the shared event model (regime.hpp interleaved_wall_ms through
// choose_pipeline) over `chunks` x `virtual_stages`; v is legal when every one of the world*v stages keeps at least
// `min_layers` whole layers. The map is balance_map over `layer_ms` (uniform when empty). Scheduling only: every layer
// sees the same windows in prompt order, so the bits follow the window width alone (an engine whose width changes no
// bit may hand any width; otherwise it passes its one legal width). No window shorter than the prompt: chunk 0, v = 1.
// The choice is the layout-aware rule against the declared one-node wall (and `layout`: a tensor_split pack whose whole
// stage layers do not fit next to its decode layout stays on its tensor route): when the pipeline does not win, the plan
// is the no-window shape (chunk 0, v = 1) and choice.mode / choice.reason say why, for the caller to route one node.
template <class Legal>
[[nodiscard]] StagePlan plan_stages(std::uint64_t rows, std::uint32_t layers, const LayerPipeCost& cost,
    std::span<const std::uint32_t> chunks, Legal&& legal, std::span<const std::uint32_t> virtual_stages,
    std::span<const double> layer_ms = {}, std::uint32_t min_layers = 4U, const LayoutDecl& layout = {}, unsigned world = 2U) {
    if (world < 2U || layers < world) throw std::invalid_argument("pair stage plan: a layer pipeline needs at least one layer per rank");
    if (!layer_ms.empty() && layer_ms.size() != layers) throw std::invalid_argument("pair stage plan: one cost per layer");
    const auto legal_v = [&](std::uint32_t v) { return v >= 1U && v <= layers / world / std::max(min_layers, 1U); };
    StagePlan plan;
    plan.choice = choose_pipeline(rows, cost.at(rows), chunks, std::forward<Legal>(legal), virtual_stages, legal_v, layout, world);
    if (plan.choice.mode != Mode::pipeline) plan.choice.chunk = 0U;
    else if (cost.single_ms_per_row <= 0.0) plan.choice.reason += " (one-node cost undeclared: unproven)";
    const std::uint32_t v = plan.choice.chunk == 0U ? 1U : plan.choice.virtual_stages;
    plan.choice.virtual_stages = v;
    const std::vector<double> uniform(layer_ms.empty() ? layers : 0U, 1.0);
    plan.map = balance_map(layer_ms.empty() ? std::span<const double>(uniform) : layer_ms, 0.0, v,
        [](std::uint32_t) { return true; }, world);
    return plan;
}

// One direction of the pair link: ordered send/receive of that direction's frames and their ACKs.
struct PipeLink {
    Pipe::Send send;
    Pipe::Receive receive;
    std::function<void()> abort;
    Pipe::TransferPiece transfer_piece = {};
};
struct StagePipeLinks {
    PipeLink outgoing;  // this rank -> next rank, when the map has that boundary
    PipeLink incoming;  // previous rank -> this rank, when the map has that boundary
};
struct StageStep { std::uint32_t stage = 0; std::uint64_t chunk = 0; };

class StagePipes {
public:
    // `forward` carries even boundaries (rank 0 sends), `reverse` odd ones (rank 1 sends). At v = 1 the reverse
    // link is never used. options.validate is the engine's validator; StagePipes checks [42]-[44] first.
    StagePipes(unsigned rank, StageMap map, std::uint64_t chunks, PipeLink forward, PipeLink reverse, PipeOptions options,
        std::function<std::shared_ptr<PipeStaging>()> staging = {}, Pipe::Checksum checksum = {})
        : StagePipes(rank, pair_map(std::move(map)), chunks,
            rank == 0U ? StagePipeLinks{std::move(forward), std::move(reverse)}
                       : StagePipeLinks{std::move(reverse), std::move(forward)},
            std::move(options), std::move(staging), std::move(checksum)) {}

    StagePipes(unsigned rank, StageMap map, std::uint64_t chunks, StagePipeLinks links, PipeOptions options,
        std::function<std::shared_ptr<PipeStaging>()> staging = {}, Pipe::Checksum checksum = {})
        : rank_(rank), map_(std::move(map)), chunks_(chunks) {
        map_.validate(map_.layers());
        if (rank_ >= map_.world || !valid_stage_shape(chunks_, map_.virtual_stages(), stage_group_chunks, map_.world))
            throw std::invalid_argument("pair stage pipes: invalid rank or oversized stage shape");
        const unsigned in_dir = incoming_rank();
        const auto check_link = [&](unsigned producer, const PipeLink& link) {
            if (count(producer) != 0U && (!link.send || !link.receive || !link.abort))
                throw std::invalid_argument("pair stage pipes: missing directed link");
        };
        check_link(rank_, links.outgoing);
        check_link(in_dir, links.incoming);
        const std::uint32_t stages = map_.stages();
        for (std::uint64_t base = 0; base < chunks_; base += stage_group_chunks)
            for (std::uint32_t s = rank_; s < stages; s += map_.world)
                for (std::uint64_t c = base; c < std::min<std::uint64_t>(chunks_, base + stage_group_chunks); ++c)
                    order_.push_back({s, c});
        options.wire_version = wire_version();
        auto& out_link = links.outgoing;
        auto& in_link = links.incoming;
        if (count(rank_) != 0U)
            out_ = std::make_unique<Pipe>(0U, count(rank_), out_link.send, out_link.receive, out_link.abort, options, staging,
                checksum, out_link.transfer_piece);
        if (count(in_dir) != 0U) {
            auto in_options = options;
            in_options.validate = [this, engine = options.validate, in_dir](const PipeHeader& header, std::uint64_t sequence) {
                if (header[42] != wire_version()) throw std::runtime_error("pair stage seam wire version mismatch");
                if (wire_version() == 4U) {
                    // Recover the boundary in the producer's group -> round -> chunk order.
                    const auto rounds = stage_link_rounds(in_dir, map_.virtual_stages(), map_.world);
                    const auto base = sequence / (stage_group_chunks * rounds) * stage_group_chunks;
                    const auto size = std::min<std::uint64_t>(stage_group_chunks, chunks_ - base);
                    const auto round = (sequence - base * rounds) / size;
                    if (header[43] != round * map_.world + in_dir || header[44] != fnv_)
                        throw std::runtime_error("pair stage seam boundary or stage map mismatch");
                }
                return engine(header, sequence);
            };
            in_ = std::make_unique<Pipe>(1U, count(in_dir), in_link.send, in_link.receive, in_link.abort, std::move(in_options),
                staging, checksum, in_link.transfer_piece);
        }
    }
    // Receive workers capture this wrapper; its address must stay stable until they stop.
    StagePipes(StagePipes&&) = delete;
    StagePipes& operator=(StagePipes&&) = delete;

    const StageMap& map() const noexcept { return map_; }
    unsigned rank() const noexcept { return rank_; }
    std::uint64_t chunks() const noexcept { return chunks_; }
    std::uint64_t wire_version() const noexcept { return map_.wire_version(); }
    // This rank's execution order: (stage, chunk), groups of stage_group_chunks, depth-first inside a group.
    const std::vector<StageStep>& order() const noexcept { return order_; }
    std::uint64_t count(unsigned producer) const noexcept {
        return producer < map_.world ? chunks_ * stage_link_rounds(producer, map_.virtual_stages(), map_.world) : 0U;
    }
    std::uint64_t sequence(std::uint64_t chunk, std::uint32_t boundary) const {
        if (chunk >= chunks_ || boundary >= map_.stages() - 1U) throw std::out_of_range("pair stage seam: no such boundary");
        return stage_sequence(chunk, boundary, chunks_, map_.virtual_stages(), stage_group_chunks, map_.world);
    }
    // Producer (owner of stage `boundary`): the pipe-owned words are set; the engine adds its own and releases.
    // A step releases its input before it acquires its output (load, fence, release_in, then compute and save). With
    // two slots per direction, holding the input while waiting for an output slot is a circular wait at v > 1:
    // the output slot frees only when the peer consumes, and the peer can be waiting for this rank's ACK of the held
    // input. That is what deadlocked Qwen4 v=3 over usb4 (k-tkc4 t1r). regime.hpp interleaved_wall_ms prices the
    // release-at-load form.
    // The mirror case is refused too: a held output frame is not on the wire yet, so waiting for an input with it
    // held can wait for a peer that waits for that very frame. Both checks throw std::logic_error instead of hanging.
    PipeFrame& acquire_out(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_)
            throw std::logic_error("pair stage seam: release the step's input frame before acquiring its output "
                                   "(hold-and-wait deadlocks interleaved stages)");
        if (held_out_) throw std::logic_error("pair stage seam: one output frame at a time (release the previous one first)");
        const auto q = checked(chunk, boundary, rank_, next_out_);
        auto& frame = out_->acquire(q);
        held_out_ = true;
        frame.header[1] = q;
        frame.header[41] = count(rank_);
        if (wire_version() == 4U) { frame.header[43] = boundary; frame.header[44] = fnv_; }
        return frame;
    }
    void release_out(std::uint64_t chunk, std::uint32_t boundary) {
        // Only an acquired frame is released: a release without acquire_out would publish a slot the engine never
        // filled under the next sequence number.
        if (!held_out_) throw std::logic_error("pair stage seam: release of an output frame that was not acquired");
        out_->release(advance(chunk, boundary, rank_, next_out_));
        held_out_ = false;
    }
    // Consumer (owner of stage boundary + 1): the only way to read a seam is a scoped InFrame. The engine loads the
    // rows, fences, then calls release() (or leaves the scope), so no adapter can carry an input frame into the
    // step's compute or its output acquire. Leaving the scope by an exception does not acknowledge the frame (it was
    // not consumed); the pipes stay poisoned and every later frame call throws instead of waiting.
    class InFrame {
    public:
        InFrame(InFrame&& other) noexcept
            : pipes_(std::exchange(other.pipes_, nullptr)), frame_(other.frame_), sequence_(other.sequence_),
              unwinding_(other.unwinding_) {}
        InFrame(const InFrame&) = delete;
        InFrame& operator=(const InFrame&) = delete;
        InFrame& operator=(InFrame&&) = delete;
        ~InFrame() {
            if (!pipes_) return;
            if (std::uncaught_exceptions() > unwinding_) {  // not consumed: no ACK; the slot stays busy, refuse from now on
                pipes_->poisoned_ = true;
                pipes_->held_in_ = false;
            } else pipes_->release_in(sequence_);
        }
        PipeFrame& frame() const {
            if (!pipes_) throw std::logic_error("pair stage seam: input frame used after its release");
            return *frame_;
        }
        // Call right after the engine's load fence: the slot goes back to the peer (ACK) now.
        void release() {
            if (!pipes_) throw std::logic_error("pair stage seam: input frame released twice");
            std::exchange(pipes_, nullptr)->release_in(sequence_);
        }
        bool held() const noexcept { return pipes_ != nullptr; }
    private:
        friend class StagePipes;
        InFrame(StagePipes& owner, PipeFrame& slot, std::uint64_t q) noexcept
            : pipes_(&owner), frame_(&slot), sequence_(q), unwinding_(std::uncaught_exceptions()) {}
        StagePipes* pipes_;
        PipeFrame* frame_;
        std::uint64_t sequence_;
        int unwinding_;
    };
    [[nodiscard]] InFrame load_in(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_) throw std::logic_error("pair stage seam: one input frame at a time (release the previous one first)");
        if (held_out_)
            throw std::logic_error("pair stage seam: release the output frame before waiting for an input "
                                   "(hold-and-wait deadlocks interleaved stages)");
        const auto q = checked(chunk, boundary, incoming_rank(), next_in_);
        auto& frame = in_->acquire(q);
        held_in_ = true;
        return InFrame(*this, frame, q);
    }
    bool holds_input() const noexcept { return held_in_; }
    bool holds_output() const noexcept { return held_out_; }
    // Every frame of both directions was consumed (both transports may then carry the hand-off).
    void finish() {
        if (poisoned_) throw std::logic_error("pair stage seam: an input frame was abandoned by an exception");
        if (held_in_ || held_out_) throw std::logic_error("pair stage seam: finish with a frame still held");
        // Waiting for the closing acknowledgements of frames this rank never sent (or for inputs it never consumed)
        // has no traffic that could end it: refuse an incomplete order instead of waiting.
        if ((out_ && next_out_ != count(rank_)) || (in_ && next_in_ != count(incoming_rank())))
            throw std::logic_error("pair stage seam: finish before every frame of the shared stage order was sent and consumed");
        if (out_) out_->finish(count(rank_));
        if (in_) in_->finish(count(incoming_rank()));
    }
private:
    static StageMap pair_map(StageMap map) {
        if (map.world != 2U) throw std::invalid_argument("pair stage pipes: two-direction constructor requires world 2");
        return map;
    }
    unsigned incoming_rank() const noexcept { return rank_ == 0U ? map_.world - 1U : rank_ - 1U; }
    // Only InFrame releases an input: the sequence was checked against the shared order when it was acquired.
    void release_in(std::uint64_t q) {
        in_->release(q);
        ++next_in_;
        held_in_ = false;
    }
    std::uint64_t checked(std::uint64_t chunk, std::uint32_t boundary, unsigned producer, std::uint64_t next) const {
        if (poisoned_) throw std::logic_error("pair stage seam: an input frame was abandoned by an exception");
        if (map_.owner(boundary) != producer) throw std::logic_error("pair stage seam: boundary of the other direction");
        const auto q = sequence(chunk, boundary);
        if (q != next) throw std::logic_error("pair stage seam: frame out of the shared stage order");
        return q;
    }
    std::uint64_t advance(std::uint64_t chunk, std::uint32_t boundary, unsigned producer, std::uint64_t& next) {
        const auto q = checked(chunk, boundary, producer, next);
        ++next;
        return q;
    }
    unsigned rank_;
    StageMap map_;
    std::uint64_t chunks_;
    std::uint64_t fnv_ = map_.fnv();
    std::vector<StageStep> order_;
    std::uint64_t next_out_ = 0, next_in_ = 0;
    bool held_in_ = false;   // an acquired input frame not released yet (acquire_out refuses while set)
    bool held_out_ = false;  // an acquired output frame not released yet (load_in refuses while set)
    bool poisoned_ = false;  // an InFrame left its scope by an exception (its slot stays busy: refuse, never wait)
    std::unique_ptr<Pipe> out_, in_;  // declared last: destroyed (workers stopped) before the state above
};
} // namespace strix::pair
