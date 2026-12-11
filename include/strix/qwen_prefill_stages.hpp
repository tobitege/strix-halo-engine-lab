#pragma once
// Qwen pair interleaved virtual stages (MMPIPE-PLAN PR-3; design option C from main, 16-11 11:30).
// One session and one chunk cursor per rank stay. Each advance runs one (stage, layer range, chunk) step of the shared
// executor (pair::layers::prefill / prefill_local, StageOps::step); the layer range is published in qwen_pp::pipe_step. The frontier is
// a per-stage position vector inside the same session (StageFrontier, swapped in around each step), the lineage
// is chained per stage, and the session lineage is the fold of the stage lineages in stage order, so v = 1 (one
// stage per rank) is exactly today's chain. Home: specific (Qwen adapter: cursor view / frontier swap and the
// pipe_step publication); the step loop, the seam frames and their order are the shared executor's
// (pair/layer_pipeline.hpp prefill / prefill_local over pair/stage_map.hpp), the one Hy4 binds too.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/arithmetic_lineage.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/qwen_prefill_pair.hpp"
#include "strix/qwen_prefill_pipeline.hpp"

namespace strix::qwen_pp {
// Layers of stage `stage`. A map with a single stage pair covering the model end to end is never "split".
inline LayerRange stage_range(const pair::StageMap& map, std::uint32_t stage) {
    if (stage + 1U >= map.cuts.size()) throw std::out_of_range("qwen stage range: no such stage");
    const auto text = map.cuts[stage].text() + ":" + map.cuts[stage + 1U].text();
    return parse_range(text.c_str(), map.layers());
}

// One stage's session frontier: what one session frontier was before stages, per stage.
struct StageFrontier {
    std::uint64_t next_position = 0;
    std::uint64_t committed_tokens = 0;
    ArithmeticLineage lineage;
};

// Every stage runs the same canonical chunks with the same plan identities, so each stage chain equals the
// one-stage chain; the fold takes the first stage's chain and taints the result if any later stage differs.
inline ArithmeticLineage fold_stage_lineages(std::span<const StageFrontier> stages) {
    if (stages.empty()) throw std::invalid_argument("qwen stage lineage fold needs a stage");
    ArithmeticLineage out = stages.front().lineage;
    for (const auto& stage : stages.subspan(1U))
        if (stage.lineage.tainted || stage.lineage.intervals != out.intervals ||
            stage.lineage.history_identity != out.history_identity || stage.next_position != stages.front().next_position)
            out.tainted = true;
    return out;
}

// Qwen's StageOps for the shared interleaved executor (pair::layers::prefill on a pair rank, prefill_local for the
// one-node identity emulation): StageOps::step with inline seams. One cursor and one session: before each step the
// stage's cursor view and frontier are swapped in and the step's layer range, seam port and map are published
// (pipe_step, pipe_context.seams / stage_map); pp_seam meets the stage boundary inside cursor.advance() and moves its
// rows through the port, which owns the frames and their order. After the step both are swapped out and `after(step)`
// runs. `slot(stage)`: the stage's index in `views` / `frontiers` (every stage on one node, or this rank's stages of a
// pair). A one-stage map runs the whole model (the unsplit step loop). Everything captured must outlive the ops.
template <class Cursor, class View, class Session, class Slot>
pair::layers::StageOps stage_ops(Cursor& cursor, Session& session, std::vector<View>& views, std::vector<StageFrontier>& frontiers,
    const pair::StageMap& map, Slot slot, std::function<void(const pair::StageStep&)> after = {}) {
    pair::layers::StageOps ops;
    ops.step = [&cursor, &session, &views, &frontiers, &map, slot, hook = std::move(after)](const pair::StageStep& step,
        const pair::layers::Window&, bool, const pair::layers::StageSeamPort& port) {
        const auto index = static_cast<std::size_t>(slot(step.stage));
        const auto swap = [&] {
            cursor.swap_stage(views.at(index));
            auto& front = frontiers.at(index);
            std::swap(session.next_position, front.next_position);
            std::swap(session.committed_tokens, front.committed_tokens);
            std::swap(session.arithmetic_lineage, front.lineage);
        };
        struct Published {
            ~Published() { pipe_step = {}; pipe_context.seams = nullptr; pipe_context.stage_map = nullptr; }
        };
        // The stage's view and frontier are swapped back on every exit, including an exception from advance():
        // a failed step must not leave the cursor and session holding another stage's state.
        struct Restore {
            const decltype(swap)& again;
            ~Restore() { again(); }
        };
        bool ran = false;
        {
            swap();
            const Restore restore{swap};
            const Published published;
            const auto stages = map.stages();
            pipe_step = {true, step.stage, stages, step.chunk,
                stages == 1U ? LayerRange{0U, map.layers(), false} : stage_range(map, step.stage)};
            pipe_context.seams = &port;
            pipe_context.stage_map = &map;
            ran = cursor.advance();
        }
        if (!ran) throw std::runtime_error("qwen stage steps: cursor ended before its planned units");
        if (hook) hook(step);
    };
    return ops;
}

// The cursor plan's units as the executor's windows (prompt-relative rows, in prompt order).
template <class Unit>
std::vector<pair::layers::Window> stage_windows(std::span<const Unit> units) {
    std::vector<pair::layers::Window> out;
    out.reserve(units.size());
    for (const auto& unit : units) {
        if (unit.end <= unit.begin || unit.end > 0xFFFFFFFFULL || (!out.empty() && unit.begin != out.back().start + out.back().rows))
            throw std::invalid_argument("qwen stage windows: the cursor plan is not contiguous prompt rows");
        out.push_back({static_cast<std::uint32_t>(unit.begin), static_cast<std::uint32_t>(unit.end - unit.begin)});
    }
    return out;
}

// A serial row has no seam (the pair path refuses such a plan too): with more than one stage, every stage step would
// run its whole model for that row on the one emulated session. One stage runs the plan as the unsplit step loop.
inline void require_stage_seams(std::uint32_t stages, std::uint64_t serial_rows) {
    if (stages > 1U && serial_rows)
        throw std::invalid_argument("stage emulation plan has " + std::to_string(serial_rows) +
            " serial rows (no seam for a serial row; the tail owners must cover the prompt on the 16-row grain)");
}
} // namespace strix::qwen_pp
