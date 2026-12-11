// strix-exec-spec-decode: greedy decode through the TOML spec Program (models/spec/<model>.toml lowered onto the HIP
// catalogue, bound by the production-call binders) next to the production decode of the SAME loaded engine, comparing
// the token ids and the logits bits of every step. Correctness only (EXACT, one slot), no timing.
//
// Per prompt: production prefill + N greedy decode steps (ids + host logits recorded); the engine goes back to
// position 0, prefills the same prompt again, and the spec Program decodes N steps from the same first token on the
// engine's own caches / session. PASS = identical ids and identical logits bits at every step.
//   hy4      hy4::hipbind::Forward (step() per position) and the forward's exec_state() bound into Hy4BindState;
//            programs per position regime (prefix_dense / group_close / prefix_select / both), logits = the arena
//            value "logits" read after each step.
//   inkling2 inkling2::MiniResidentDecoder (eager, no step graphs, no drafter); the spec program drives the production
//            calls through exec::Inkling2Walk inside the session's append transaction; logits = the decoder's score row.
// The looped inkling2 core must expand to 48 visits (stage-graph visits): the runner prints the program's attention
// call count first and refuses ("inkling2 BLOCKED visits") a 24-visit program.
//
// usage: strix-exec-spec-decode --model hy4|inkling2 --root SRC --spec models/spec/X.toml
//            (hy4: --part P1 --part P2 ...  | inkling2: --checkpoint DIR)  --ids 1,2,3 [--ids ...] [--steps 64]
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>

#include "exec/executor_hip.hpp"
#include "exec/hip_binders_hy4.hpp"
#include "exec/hip_inkling2_walk.hpp"
#include "exec/hip_stage_binders.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "inkling2/inkling2_mini_resident_model.hpp"
#include "strix/exec/compiler.hpp"
#include "strix/exec/lowering.hpp"
#include "strix/graph/launch_plan.hpp"
#include "strix/graph/model_decl.hpp"
#include "strix/model_description.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ex = strix::exec;
namespace gr = strix::graph;
namespace md = strix::model_description;
namespace fs = std::filesystem;

void hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct Options {
    std::string model, spec, checkpoint;
    fs::path root = ".";
    std::vector<fs::path> parts;
    std::vector<std::vector<std::uint32_t>> prompts;
    std::uint32_t steps = 64;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(a));
            return argv[++i];
        };
        if (a == "--model") o.model = next();
        else if (a == "--root") o.root = next();
        else if (a == "--spec") o.spec = next();
        else if (a == "--checkpoint") o.checkpoint = next();
        else if (a == "--part") o.parts.emplace_back(next());
        else if (a == "--steps") o.steps = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--ids") {
            std::vector<std::uint32_t> ids;
            std::stringstream text(next());
            for (std::string item; std::getline(text, item, ',');) ids.push_back(static_cast<std::uint32_t>(std::stoul(item)));
            if (ids.empty()) throw std::invalid_argument("--ids needs at least one token");
            o.prompts.push_back(std::move(ids));
        } else throw std::invalid_argument("unknown argument " + std::string(a));
    }
    if ((o.model != "hy4" && o.model != "inkling2") || o.spec.empty() || o.prompts.empty() || o.steps == 0U)
        throw std::invalid_argument("usage: --model hy4|inkling2 --root SRC --spec SPEC (--part P.. | --checkpoint DIR) --ids a,b,c [--steps N]");
    return o;
}

gr::ModelDecl inspect(const Options& o) {
    return gr::inspect_model_decl(md::load(o.spec, md::TableSyntax::root_array_tables),
                                  gr::ModelDeclOptions{o.root / "data/graph/templates"});
}

// Lowest token on ties: the device greedy rule of both engines.
std::uint32_t argmax(const std::vector<float>& v) {
    return static_cast<std::uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

struct Trace {
    std::vector<std::uint32_t> ids;
    std::vector<std::vector<float>> logits;
};

// First differing step, or -1.
int compare(const Trace& production, const Trace& spec, std::string& why) {
    const auto n = std::min(production.ids.size(), spec.ids.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (production.ids[i] != spec.ids[i]) {
            why = "id " + std::to_string(production.ids[i]) + " vs " + std::to_string(spec.ids[i]);
            return static_cast<int>(i);
        }
        const auto& a = production.logits[i];
        const auto& b = spec.logits[i];
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            std::size_t first = 0;
            while (first < std::min(a.size(), b.size()) && std::memcmp(&a[first], &b[first], sizeof(float)) == 0) ++first;
            why = "logits bits (first column " + std::to_string(first) + ")";
            return static_cast<int>(i);
        }
    }
    if (production.ids.size() != spec.ids.size()) {
        why = "length " + std::to_string(production.ids.size()) + " vs " + std::to_string(spec.ids.size());
        return static_cast<int>(n);
    }
    return -1;
}

// ---- hy4 --------------------------------------------------------------------------------------------------------
namespace hb = strix::hy4::hipbind;

struct Hy4Programs {
    ex::Program dense, close, select, select_close;
    const ex::Program& at(std::uint32_t pos, std::uint32_t select_after, std::uint32_t group) const {
        const bool closes = group != 0U && (pos + 1U) % group == 0U;
        if (select_after != 0U && pos >= select_after) return closes ? select_close : select;
        return closes ? close : dense;
    }
};

bool run_hy4(const Options& o) {
    const auto decl = inspect(o);
    const auto desc = md::load(o.spec, md::TableSyntax::root_array_tables);
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    if (!lowering.complete()) throw std::runtime_error("hy4 spec lowering is incomplete");
    const auto& g = decl.stages;

    hb::ForwardOptions fo;
    fo.parts = o.parts;
    std::uint32_t longest = 0;
    for (const auto& p : o.prompts) longest = std::max(longest, static_cast<std::uint32_t>(p.size()));
    fo.context = std::max<std::uint32_t>(4096U, longest + o.steps + 8U);
    hb::Forward forward(fo);
    const auto& c = forward.config();
    const auto exported = forward.exec_state();

    ex::Hy4BindState st;
    st.config = &c;
    st.context = exported.context;
    st.latent = exported.latent;
    st.token_keys = exported.token_keys;
    st.group_keys = exported.group_keys;
    st.query_image = exported.query_image;
    st.cos_idx = exported.cos_idx;
    st.sin_idx = exported.sin_idx;
    st.cos_swa = exported.cos_swa;
    st.sin_swa = exported.sin_swa;
    st.device_position = exported.device_position;
    st.flag = exported.flag;
    st.hc_partial = exported.hc_partial;
    st.iota = exported.iota;
    st.list_n = exported.list_n;
    st.host_list_n = exported.host_list_n;
    st.index_list = exported.index_list;
    st.index_count = exported.list_n;  // the forward's select writes the list length into list_n
    st.score_keys = exported.score_keys;
    st.hist = exported.hist;
    st.group_cap = exported.group_cap;
    st.gate_codes = exported.gate_codes;
    st.down_codes = exported.down_codes;
    st.gate_deltas = exported.gate_deltas;
    st.gate_sums = exported.gate_sums;
    st.down_deltas = exported.down_deltas;
    st.down_sums = exported.down_sums;
    st.expert_status = exported.expert_status;
    st.greedy_partials = exported.greedy_partials;
    st.greedy_bytes = exported.greedy_bytes;
    st.greedy_reply = static_cast<strix::HipGreedyRowsReply*>(exported.greedy_reply);
    for (const auto& [layer, w1] : exported.engram_w1) st.engram_w1.emplace(static_cast<std::int32_t>(layer), w1);
    st.engram_stage = exported.engram_stage;
    st.engram_read = [&](std::int32_t layer, const ex::HipStepHost& step, std::span<std::uint8_t> rows) {
        const auto it = std::find(c.engram_layers.begin(), c.engram_layers.end(), static_cast<std::uint32_t>(layer));
        if (it == c.engram_layers.end()) throw std::invalid_argument("hy4 runner: Engram read on a non-Engram layer");
        exported.engram_read(static_cast<std::uint32_t>(it - c.engram_layers.begin()), step.tokens, step.position, rows);
    };

    ex::HipExecutor executor(forward.stream_handle());
    ex::HipStepHost step;
    ex::HipBindContext ctx;
    ctx.step = &step;
    ctx.step_output = executor.output();
    ctx.weight = [&](std::string_view symbol, std::int32_t layer) {
        std::string name(symbol);
        if (const auto* v = desc.find("source.names." + name))
            if (const auto* text = std::get_if<std::string>(&v->data)) name = *text;
        if (const auto at = name.find("{L}"); at != std::string::npos) {
            if (layer < 0) throw std::invalid_argument("hy4 runner: layer weight " + name + " on an edge stage");
            name.replace(at, 3, std::to_string(layer));
        }
        const auto w = exported.weight(name);
        return ex::HipDeviceTensor{w.data, w.type, w.bytes, w.width};
    };
    // Value rows: exact where a binder sizes a copy by the value (x / embed, rope outputs, logits), else a bound.
    const auto buffers = [&](const ex::ProgramKey&, const gr::Instance& in) {
        const std::string_view v = in.decl->out;
        std::uint64_t bytes = 4U << 20U;
        if (v == "x" || v == "embed") bytes = 4ULL * c.hidden * 4U;
        else if (v == "q") bytes = std::uint64_t{c.heads.at(static_cast<std::size_t>(in.layer))} * c.qk_head() * 4U;
        else if (v == "ckv") bytes = std::uint64_t{c.kv_lora + c.qk_rope} * 4U;
        else if (v == "pooled") bytes = std::uint64_t{c.index_dim} * 4U;
        else if (v == "iq") bytes = std::uint64_t{c.index_heads} * c.index_dim * 4U;
        else if (v == "logits") bytes = std::uint64_t{c.vocab} * 4U;
        return ex::BufferLayout{ex::BufferStorage::arena, bytes, 0U};
    };
    const auto binders = ex::hy4_stage_binders(ctx, st);
    const auto compile_all = [&] {
        ex::Compiler compiler(g, buffers, ex::hip_stage_resolver(lowering, binders));
        const auto one = [&](std::uint32_t slot, gr::Pos pos) {
            ex::ProgramKey key{};
            key.pos = pos;
            return compiler.compile(key, gr::launch_plan(g, slot, 1U, gr::FusionPolicy{}));
        };
        Hy4Programs p;
        const auto sa = g.select_after, gp = std::max<std::uint32_t>(g.group, 1U);
        p.dense = one(0U, gr::Pos::prefix_dense);
        p.close = one(gp - 1U, gr::Pos::group_close);
        p.select = one(sa, gr::Pos::prefix_select);
        p.select_close = one(sa + (gp - 1U - sa % gp), gr::Pos::group_close);
        return p;
    };
    // Offsets do not depend on the base: plan once against a placeholder, then bind to the real arena.
    ctx.arena = reinterpret_cast<std::byte*>(std::uintptr_t{1} << 20U);
    ctx.arena_bytes = std::numeric_limits<std::uint64_t>::max() / 2U;
    std::uint64_t arena_bytes = 0;
    {
        const auto probe = compile_all();
        for (const auto* p : {&probe.dense, &probe.close, &probe.select, &probe.select_close})
            arena_bytes = std::max(arena_bytes, p->arena.total_bytes);
    }
    void* arena = nullptr;
    hip_check(hipMalloc(&arena, arena_bytes), "arena");
    ctx.arena = static_cast<std::byte*>(arena);
    ctx.arena_bytes = arena_bytes;
    const auto programs = compile_all();
    std::cout << "SPECDEC hy4 programs: " << programs.dense.launches.size() << " launches (dense), arena "
              << arena_bytes << " B\n";
    const auto logits_at = [&](const ex::Program& p) -> const std::byte* {
        const ex::BufferBinding* found = nullptr;
        for (const auto& b : p.buffers)
            if (b.symbol == "logits" && b.generation != 0U && b.layout.storage == ex::BufferStorage::arena &&
                (!found || b.generation > found->generation))
                found = &b;
        if (!found) throw std::runtime_error("hy4 runner: the program has no logits value");
        return ctx.arena + found->arena_offset;
    };

    bool pass = true;
    std::vector<float> state;
    for (std::size_t n = 0; n < o.prompts.size(); ++n) {
        const auto& prompt = o.prompts[n];
        Trace production, spec;
        // production
        forward.reset();
        std::vector<float> logits;
        for (const auto t : prompt) logits = forward.step(t, state);
        auto token = argmax(logits);
        for (std::uint32_t i = 0; i < o.steps; ++i) {
            production.ids.push_back(token);
            logits = forward.step(token, state);
            production.logits.push_back(logits);
            token = argmax(logits);
        }
        // spec: same prompt through production, then the spec programs on the forward's caches
        forward.reset();
        for (const auto t : prompt) logits = forward.step(t, state);
        token = argmax(logits);
        std::vector<std::uint32_t> history(prompt.begin(), prompt.end());
        auto position = static_cast<std::uint32_t>(prompt.size());
        const auto on_step = [&](std::uint32_t fed, std::uint32_t p) {
            history.push_back(fed);
            step.token = fed;
            step.position = p;
            step.tokens = history;
            // the per-step host actions of Forward::step: position words, expert status clear
            const std::uint32_t words[4] = {p, p / c.index_ratio * c.index_ratio, p / c.index_ratio, 0U};
            hip_check(hipMemcpy(st.device_position, words, sizeof words, hipMemcpyHostToDevice), "position words");
            hip_check(hipMemset(st.expert_status, 0, 8U * std::size_t{c.layers} * 4U), "expert status clear");
        };
        const auto pick = [&](std::uint32_t p) -> const ex::Program& { return programs.at(p, g.select_after, g.group); };
        for (std::uint32_t i = 0; i < o.steps; ++i, ++position) {
            spec.ids.push_back(token);
            const auto picks = ex::hip_greedy_decode(executor, programs.dense, token, position, 1U, {}, on_step, pick);
            std::vector<float> row(c.vocab);
            hip_check(hipMemcpy(row.data(), logits_at(pick(position)), row.size() * sizeof(float), hipMemcpyDeviceToHost),
                      "logits read");
            spec.logits.push_back(std::move(row));
            if (picks.empty()) break;
            token = picks.front();
        }
        std::string why;
        const int at = compare(production, spec, why);
        std::cout << "SPECDEC hy4 prompt " << n << ": " << (at < 0 ? "PASS" : "FAIL step " + std::to_string(at) + " " + why)
                  << " (" << production.ids.size() << " steps)\n";
        pass = pass && at < 0;
    }
    hip_check(hipFree(arena), "arena free");
    return pass;
}

// ---- inkling2 ---------------------------------------------------------------------------------------------------
namespace ink = strix::inkling2;
using Walk = ex::Inkling2Walk<ink::MiniForwardBackend>;

// Counts the attention calls of one program run without a device (recorder of Inkling2StepCalls).
struct CallCount final : ex::Inkling2StepCalls {
    unsigned attention_calls = 0;
    void embed(const ex::HipStepHost&) override {}
    void copy(ex::Inkling2Copy, ex::Inkling2Visit) override {}
    void attention_input(ex::Inkling2Visit) override {}
    void attention(ex::Inkling2Visit) override { ++attention_calls; }
    void moe(ex::Inkling2Visit) override {}
    void capture_bank(ex::Inkling2Visit) override {}
    void final_norm() override {}
    void head(const ex::HipStepHost&) override {}
    void pick(ex::HipStepOut* out) override { out->id = 0U; }
};

bool run_inkling2(const Options& o) {
    const auto decl = inspect(o);
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    if (!lowering.complete()) throw std::runtime_error("inkling2 spec lowering is incomplete");
    const auto& g = decl.stages;
    const auto plan = gr::launch_plan(g, 0U, 1U, gr::FusionPolicy{});
    const auto buffers = [](const ex::ProgramKey&, const gr::Instance&) {
        return ex::BufferLayout{ex::BufferStorage::arena, 16U, 0U};  // the walk owns the images: no arena value is read
    };
    // Visit expansion gate: a 24-visit program cannot match the looped production walk.
    {
        CallCount count;
        ex::HipStepHost step;
        ex::HipStepOut out{};
        ex::HipBindContext ctx;
        ctx.step = &step;
        ctx.step_output = &out;
        const ex::Inkling2BindState state{&count};
        ex::Compiler compiler(g, buffers, ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state)));
        const auto program = compiler.compile(ex::ProgramKey{}, plan);
        for (std::size_t i = 0; i < program.launches.size(); ++i) {
            const auto& l = program.launches[i];
            if (l.fn) l.fn(std::span(program.args).subspan(l.args_offset, l.args_bytes), l.grid, nullptr);
        }
        std::cout << "SPECDEC inkling2 program: " << count.attention_calls << " attention calls\n";
        if (count.attention_calls != 48U) {
            std::cout << "inkling2 BLOCKED visits\n";
            return false;
        }
    }

    std::uint32_t longest = 0;
    for (const auto& p : o.prompts) longest = std::max(longest, static_cast<std::uint32_t>(p.size()));
    const unsigned positions = longest + o.steps + 8U;
    ink::MiniResidentDecoder decoder(o.checkpoint, positions, std::max(1U, longest), false, false);
    auto& backend = decoder.step_program_backend();
    auto& session = decoder.step_program_state();
    const auto workspace = decoder.step_program_workspace();
    ex::HipStepHost step;
    ex::HipStepOut picked{};
    Walk::Hooks hooks;
    hooks.embed = [&](const ex::HipStepHost& s, Walk::ConstRows) { decoder.step_program_embed(s.token); };
    hooks.head = [&](const ex::HipStepHost&, Walk::ConstRows final_rows) { decoder.step_program_head(final_rows.data()); };
    hooks.pick = [&](ex::HipStepOut* out) {
        out->id = decoder.step_program_pick();
        out->status = 0U;
    };
    Walk walk(backend, session, workspace, decoder.step_program_embeddings(), decoder.step_program_hidden(), hooks);
    ex::HipBindContext ctx;
    ctx.step = &step;
    ctx.step_output = &picked;  // the pick hook writes the host row
    const ex::Inkling2BindState state{&walk};
    ex::Compiler compiler(g, buffers, ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state)));
    const auto program = compiler.compile(ex::ProgramKey{}, plan);
    ex::HipExecutor executor(static_cast<void*>(backend.stream()));

    bool pass = true;
    const auto vocab = ink::MiniResidentModel::output_vocabulary;
    for (std::size_t n = 0; n < o.prompts.size(); ++n) {
        const std::vector<unsigned> prompt(o.prompts[n].begin(), o.prompts[n].end());
        Trace production, spec;
        std::vector<float> logits(vocab);
        decoder.reset_gate_session();
        auto token = decoder.prefill(prompt, logits);
        for (std::uint32_t i = 0; i < o.steps; ++i) {
            production.ids.push_back(token);
            token = decoder.decode(token, logits);
            production.logits.push_back(logits);
        }
        decoder.reset_gate_session();
        token = decoder.prefill(prompt, logits);
        for (std::uint32_t i = 0; i < o.steps; ++i) {
            spec.ids.push_back(token);
            const ink::MiniResidentChunk chunk{session.committed(), 1U};
            step.token = token;
            step.position = static_cast<std::uint32_t>(chunk.first_position);
            strix::session::StepReplayRow row{};
            row.input = {step.position, token};
            row.flags = strix::session::step_replay_valid;
            const ex::HipStepIn input{std::span(&row, 1U), 0U, i, 0U};
            ex::HipTicket ticket{};
            ex::HipStepOut ignored{};
            session.append(backend.programs(), chunk, workspace.convolution_checkpoint, workspace.kv_checkpoint,
                [&] {
                    walk.begin(chunk);
                    ticket = executor.submit(program, input);
                },
                [&] { executor.wait(ticket, std::span(&ignored, 1U)); });
            std::vector<float> row_logits(vocab);
            hip_check(hipMemcpy(row_logits.data(), decoder.step_program_scores().data(), vocab * sizeof(float),
                                hipMemcpyDeviceToHost), "logits read");
            spec.logits.push_back(std::move(row_logits));
            token = picked.id;
        }
        std::string why;
        const int at = compare(production, spec, why);
        std::cout << "SPECDEC inkling2 prompt " << n << ": "
                  << (at < 0 ? "PASS" : "FAIL step " + std::to_string(at) + " " + why) << " (" << o.steps << " steps)\n";
        pass = pass && at < 0;
    }
    return pass;
}

} // namespace

int main(int argc, char** argv) try {
    const auto o = parse(argc, argv);
    const bool pass = o.model == "hy4" ? run_hy4(o) : run_inkling2(o);
    std::cout << "SPECDEC " << o.model << (pass ? " PASS" : " FAIL") << '\n';
    return pass ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "SPECDEC ERROR " << e.what() << '\n';
    return 2;
}
