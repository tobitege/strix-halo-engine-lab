// TURBO nests FAST, over every engine (strix/engine_profile.hpp nest_turbo_over_fast, turbo_superset_table_defect) and
// the TURBO gate v2 ledger (TurboGate, turbo_gate_inventory, turbo_gate_defect). Host-only.
//   1. Every engine table registered in models/registry.toml is covered; no TURBO cell spells a drop of a FAST value.
//   2. In every probed regime of every engine (generic resolver and the Qwen / MiniMax production resolvers) the
//      resolved TURBO set contains every lever the resolved FAST set runs (same lever, a live value). The per-tier sets
//      are printed per engine with the number of TURBO entries the nest rule changed (0: the resolved TURBO set is the
//      one the table resolved before the rule, i.e. no device work changes). EXACT levers that a table deliberately
//      holds at the builtin in FAST (e.g. a sealed FAST promotion key) are printed as notes, not failures: FAST >= EXACT
//      is not this rule (AGENTS.md: the turbo set contains the fast set).
//   3. Negative fixtures: a pending TURBO cell of an unjudged row (exact schedule, pack), a TURBO `off` / builtin cell
//      and a pending lossy TURBO proposal all keep the FAST value; an explicit off still wins.
//   4. MiniMax keeps the FAST bundle (mm-fast-pf-v2) under TURBO on the IU4 base (USER 12-08 defect), FAST declines it.
//   5. TURBO gate ledger (strix/profile/gate_records.hpp GateRecord, tier turbo): no TURBO-only cell the TURBO column
//      selects has a FAIL / HOLD record (nor a ready one an UNRESOLVED record); cells whose gate v2 has not run are listed.
#include "strix/engine_profile.hpp"
#include "strix/deepseek41_pair_profile_table.hpp"
#include "strix/glm_pair_profile_table.hpp"
#include "strix/model_registry.hpp"
#include "strix/profile/gate_records.hpp"
#include "strix/profiles/ds41_rtx.hpp"
#include "strix/profiles/ernie.hpp"
#include "strix/profiles/gemma4.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/profiles/qwen.hpp"
#include "strix/profiles/qwen_cuda.hpp"
#include "strix/profiles/qwen_dense_cuda.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
#include "glm/load/glm_rank_defaults.hpp"
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/engine/mm_profile_table.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace p = strix::profile;
int failures = 0;

void require(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

p::Lookup env_of(const std::map<std::string, std::string>& vars) {
    return [&vars](const char* key) -> const char* {
        const auto it = vars.find(key);
        return it == vars.end() ? nullptr : it->second.c_str();
    };
}

p::Resolution resolve(const p::Engine& engine, p::Name tier, const p::Regime& regime = {},
                      const std::map<std::string, std::string>& vars = {}) {
    p::Inputs in;
    in.profile = tier;
    in.regime = regime;
    in.env = env_of(vars);
    return p::resolve(engine, in);
}

const p::Entry* entry_of(const std::vector<p::Entry>& entries, std::string_view lever) {
    for (const auto& e : entries)
        if (e.lever->name == lever) return &e;
    return nullptr;
}

std::string live_set(const std::vector<p::Entry>& entries) {
    std::string out;
    for (const auto& e : entries)
        if (p::live_entry(e)) out += (out.empty() ? "" : ",") + std::string(e.lever->name) + "=" + e.value;
    return out.empty() ? "(none)" : out;
}

// Every lever `lower` runs at a live value runs live in `upper` (the same value or an admitted replacement).
// advisory: collect the misses as notes instead of failures.
std::map<std::string, std::size_t> notes;
void nests(const std::vector<p::Entry>& lower, const std::vector<p::Entry>& upper, const std::string& where,
           std::string_view lower_name, std::string_view upper_name, bool advisory = false) {
    for (const auto& l : lower) {
        if (!p::live_entry(l)) continue;
        const auto* u = entry_of(upper, l.lever->name);
        if (u != nullptr && p::live_entry(*u)) continue;
        const std::string what = std::string(upper_name) + " resolves '" +
                                 (u ? u->value + "' (" + p::status_name(u->status) + ")" : std::string("<absent>'")) +
                                 " where " + std::string(lower_name) + " runs '" + l.value + "'";
        if (advisory)
            ++notes[where.substr(0, where.find(' ')) + "/" + std::string(l.lever->name) + ": " + what];
        else
            require(false, where + "/" + std::string(l.lever->name) + ": " + what);
    }
}

std::size_t nested_count(const std::vector<p::Entry>& turbo) {
    return static_cast<std::size_t>(std::ranges::count_if(turbo, [](const p::Entry& e) {
        return e.reason.find("TURBO nests FAST") != std::string::npos;
    }));
}

std::string regime_name(const p::Regime& r) {
    return std::string(r.phase == p::Phase::prefill ? "prefill" : "decode") + " ctx=" + std::to_string(r.context) +
           " lanes=" + std::to_string(r.lanes) + " dev=" + std::string(r.device);
}

void engine_tiers(const p::Engine& engine) {
    require(p::turbo_superset_table_defect(engine).empty(), p::turbo_superset_table_defect(engine));
    if (engine.turbo_version.empty()) {
        std::printf("%-22s turbo refused (no versioned TURBO name)\n", std::string(engine.tag).c_str());
        return;
    }
    auto probes = p::ladder_probes(engine);
    probes.insert(probes.begin(), p::Regime{});
    std::size_t regimes = 0, nested = 0;
    for (const auto& regime : probes) {
        const auto e = resolve(engine, p::Name::standard, regime);
        const auto f = resolve(engine, p::Name::fast, regime);
        const auto t = resolve(engine, p::Name::turbo, regime);
        const std::string where = std::string(engine.tag) + " [" + regime_name(regime) + "]";
        nests(f.entries, t.entries, where, "FAST", "TURBO");
        nests(e.entries, f.entries, where, "EXACT", "FAST", true);
        nested += nested_count(t.entries);
        if (regimes++ == 0)
            std::printf("%-22s exact = %s\n%-22s fast  = %s\n%-22s turbo = %s\n", std::string(engine.tag).c_str(),
                        live_set(e.entries).c_str(), "", live_set(f.entries).c_str(), "", live_set(t.entries).c_str());
    }
    std::printf("%-22s TURBO >= FAST checked in %zu regime(s); TURBO entries changed by the nest rule: %zu\n", "",
                regimes, nested);
}

// Fixture rows: Lever{name, env, option, value[default, fast, quality, turbo], builtin, kind, ready, runnable, target, off}
p::Lever row(std::string_view name, std::string_view env, std::array<std::string_view, 4> value, p::Kind kind,
             std::array<bool, 4> ready, std::array<bool, 4> runnable, std::string_view off = "0") {
    p::Lever l{};
    l.name = name;
    l.env = env;
    l.value = value;
    l.builtin = "0";
    l.kind = kind;
    l.ready = ready;
    l.runnable = runnable;
    l.off = off;
    l.source = "fixture receipt";
    l.identity = {{{"0", "v1"}, {"1", "v1"}, {"2", "v2"}, {"a", "v1"}, {"b", "v2"}, {"x", "v1"}}};
    return l;
}

void negative_fixtures() {
    const std::array<p::Lever, 5> rows{{
        // Unjudged exact schedule: FAST ready "1", TURBO proposes "2" (pending, not runnable).
        row("sched", "T_SCHED", {"", "1", "", "2"}, p::Kind::exact, {true, true, true, false}, {true, true, true, false}),
        // Lossy row: FAST ready "1", TURBO "2" pending.
        row("lossy", "T_LOSSY", {"", "1", "", "2"}, p::Kind::bit_changing, {true, true, true, false}, {true, true, true, false}),
        // Table defects: TURBO spells off / the builtin over a live FAST cell.
        row("spell_off", "T_OFF", {"", "1", "", "x"}, p::Kind::bit_changing, {true, true, true, true}, {true, true, true, true}, "x"),
        row("spell_builtin", "T_BUILTIN", {"", "1", "", "0"}, p::Kind::exact, {true, true, true, true}, {true, true, true, true}),
        // Pack row: FAST "a", TURBO "b" pending (not ready, not runnable in this build).
        row("pack", "T_PACK", {"", "a", "", "b"}, p::Kind::pack, {true, true, true, false}, {true, true, true, false}),
    }};
    // FAST incumbent grants of the judged rows (a lossy or pack cell runs only where a ladder row decides).
    const p::LadderRow grants[] = {p::incumbent_cell("lossy", "1", p::Name::fast, "fixture grant", "v1"),
                                   p::incumbent_cell("spell_off", "1", p::Name::fast, "fixture grant", "v1"),
                                   p::incumbent_cell("pack", "a", p::Name::fast, "fixture grant", "v1")};
    const p::Engine engine{"fixture", "", rows, false, "fixture-turbo-v1", {}, {}, grants};
    require(!p::turbo_superset_table_defect(engine).empty(), "fixture: a TURBO cell spelling off over FAST is a table defect");
    const auto t = resolve(engine, p::Name::turbo);
    for (const auto* name : {"sched", "lossy", "spell_off", "spell_builtin"}) {
        const auto* e = entry_of(t.entries, name);
        require(e != nullptr && p::live_entry(*e) && e->value == "1",
                std::string("fixture: TURBO keeps the FAST value of ") + name + " (got " + (e ? e->value : "<absent>") + ")");
    }
    const auto* pack = entry_of(t.entries, "pack");
    require(pack != nullptr && p::live_entry(*pack) && pack->value == "a", "fixture: pending TURBO pack cell keeps FAST 'a' (got " +
                (pack ? pack->value + " " + p::status_name(pack->status) + " " + pack->reason : std::string("<absent>")) + ")");
    const auto* sched = entry_of(t.entries, "sched");
    require(sched != nullptr && p::entry_declined(*sched) && sched->reason.find("TURBO nests FAST") != std::string::npos,
            "fixture: the nested entry records the declined TURBO request");
    // An explicit off wins over the nest; an explicit value is never replaced.
    const auto off = resolve(engine, p::Name::turbo, {}, {{"T_SCHED", "0"}, {"T_LOSSY", "0"}});
    require(entry_of(off.entries, "sched")->value == "0" && entry_of(off.entries, "lossy")->value == "0",
            "fixture: an explicit off still wins under TURBO");
    // The rule is the resolver's, not the test's: the production resolve_switches path (Qwen adapter) nests too.
    nests(resolve(engine, p::Name::fast).entries, t.entries, "fixture", "FAST", "TURBO");
}

void qwen_production() {
    namespace q = strix::qwen::profile;
    const std::map<std::string, std::string> none;
    for (const bool preset : {false, true}) {
        q::Inputs in;
        in.env = env_of(none);
        in.preset = preset;
        const auto e = q::resolve(p::Name::standard, in);
        const auto f = q::resolve(p::Name::fast, in);
        const auto t = q::resolve(p::Name::turbo, in);
        const std::string where = std::string("qwen production") + (preset ? " (preset)" : "");
        nests(f.entries, t.entries, where, "FAST", "TURBO");
        nests(e.entries, f.entries, where, "EXACT", "FAST", true);
        if (!preset)
            std::printf("%-22s fast  = %s\n%-22s turbo = %s (nest-changed %zu)\n", where.c_str(),
                        live_set(f.entries).c_str(), "", live_set(t.entries).c_str(), nested_count(t.entries));
    }
}

void minimax_production() {
    namespace md = strix::minimax::defaults;
    for (const char* format : {"", "fast_i4"}) {
        std::map<std::string, std::string> fe{{md::kProductProfileEnv, "fast"}}, te{{md::kProductProfileEnv, "turbo"}};
        if (*format) fe["STRIX_MMX_MODEL_FORMAT"] = te["STRIX_MMX_MODEL_FORMAT"] = format;
        const auto f = md::profile_resolution(env_of(fe));
        const auto t = md::profile_resolution(env_of(te));
        const std::string where = std::string("minimax production") + (*format ? " fast_i4" : "");
        nests(f.entries, t.entries, where, "FAST", "TURBO");
        const auto tp = md::prefill_policy(env_of(te));
        require(tp.msa_flash == 1 && tp.router_wmma,
                where + ": TURBO keeps the FAST bundle " + md::kFastBundle.profile + " (msa_flash + router_wmma)");
        const auto* flash = t.find("msa_flash");
        const auto* router = t.find("router_wmma");
        require(flash && flash->value == "1" && router && router->value == "1",
                where + ": the TURBO receipt names the bundle members as run");
        std::printf("%-22s turbo = %s (nest-changed %zu)\n", where.c_str(), live_set(t.entries).c_str(),
                    nested_count(t.entries));
    }
    const auto fi4 = md::prefill_policy(env_of({{md::kProductProfileEnv, "fast"}, {"STRIX_MMX_MODEL_FORMAT", "fast_i4"}}));
    require(fi4.msa_flash == 0 && !fi4.router_wmma, "minimax: FAST declines the bundle on fast_i4 (its FAST gate fails there)");
}

// Gemma4 resolves its own rows through the shared resolve_rows (src/gemma4/engine/profile.cpp); its TURBO column nests
// FAST through the shared ladder (an empty TURBO cell reads FAST, a TURBO band lowers to the FAST cell). Every app, the
// decode attention band edges and two lane counts.
void gemma4_production() {
    namespace g = strix::gemma4::profile;
    std::vector<p::Regime> regimes{p::Regime{}};
    for (const std::uint64_t ctx : {4096ULL, 8191ULL, 8192ULL, 32768ULL, 65536ULL, 65537ULL})
        for (const std::uint32_t lanes : {1U, 2U}) {
            p::Regime r{};
            r.phase = p::Phase::decode;
            r.context = ctx;
            r.lanes = lanes;
            r.device = "gfx1151";
            regimes.push_back(r);
        }
    for (const auto app : {g::App::engine, g::App::decode_bench, g::App::prefill_bench}) {
        std::size_t checked = 0;
        for (const auto& regime : regimes) {
            g::Inputs in;
            in.regime = regime;
            in.allow_pending = app == g::App::prefill_bench;  // the bench measures pending prefill columns by design
            const auto f = g::resolve(p::Name::fast, app, in);
            const auto t = g::resolve(p::Name::turbo, app, in);
            for (const auto& e : f.entries) {
                if (!f.active(e.lever->name)) continue;
                const auto* u = t.find(e.lever->name);
                require(t.active(e.lever->name), "gemma4 app" + std::to_string(static_cast<unsigned>(app)) + " [" +
                    regime_name(regime) + "]/" + std::string(e.lever->name) + ": TURBO resolves '" +
                    (u ? u->value : std::string("<absent>")) + "' where FAST runs '" + e.value + "'");
            }
            ++checked;
        }
        std::printf("%-22s app%u TURBO >= FAST checked in %zu regime(s)\n", "gemma4 production", static_cast<unsigned>(app),
                    checked);
    }
}

struct Ledger {
    std::string_view tag;
    std::span<const p::GateRecord> gates;
};

void turbo_gates(std::span<const p::Engine> engines, std::span<const Ledger> ledgers) {
    std::size_t pending = 0, passed = 0, selected_pending = 0;
    for (const auto& engine : engines) {
        if (engine.turbo_version.empty()) continue;
        std::span<const p::GateRecord> gates;
        for (const auto& l : ledgers)
            if (l.tag == engine.tag) gates = l.gates;
        const auto defect = p::turbo_gate_defect(engine, gates);
        require(defect.empty(), defect);
        for (const auto& item : p::turbo_gate_inventory(engine, gates)) {
            const bool pass = item.gate && item.gate->verdict == p::GateVerdict::pass;
            (pass ? passed : pending) += 1;
            if (!pass && item.bands != 0) ++selected_pending;
            const std::string verdict(item.gate ? p::verdict_name(item.gate->verdict) : "not-run");
            const std::string record(item.gate ? item.gate->gate_set : "no gate record");
            std::printf("%-22s turbo-only %s=%s %s, %zu compiled TURBO ladder row(s), gate v2 %s (%s)\n",
                        std::string(engine.tag).c_str(), std::string(item.lever).c_str(), std::string(item.value).c_str(),
                        item.provisional ? "provisional" : "ready", item.bands, verdict.c_str(), record.c_str());
        }
    }
    std::printf("TURBO gate v2 ledger: %zu PASS, %zu not yet PASS, of which %zu selected by a compiled TURBO ladder row "
                "(claim 20 is TRUE when the not-yet-PASS count is 0)\n", passed, pending, selected_pending);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) return 2;
    namespace q = strix::qwen;
    namespace qd = strix::qwen35;
    namespace mm = strix::minimax::defaults;
    const p::Engine engines[] = {
        {"qwen", "", q::profile::levers(), false, q::profile::kTurboVersion, {}, {}, q::profile::ladder_rows},
        {"qwen-cuda", "", q::cuda_profile::levers(), false, q::profile::kTurboVersion, {}, {}, q::cuda_profile::ladder_rows},
        {"deepseek41-pair", "", strix::deepseek41::pair_defaults::profile_table, false, "ds41-turbo-v1", {}, {},
         strix::deepseek41::pair_defaults::ladder_rows},
        {"deepseek41-rtx", "", strix::ds41::rtx::profile::shared_rows()},
        strix::glm::rank_defaults::product_profile_engine,
        mm::profile_engine(),
        {"qwen35", "", qd::profile::table, false, qd::profile::kTurboVersion},
        qd::hip_profile::engine(qd::hip_profile::App::decode),
        qd::hip_profile::engine(qd::hip_profile::App::spec),
        strix::hy4::profile::engine(),
        strix::inkling2::kMiniProfile,
        strix::ernie::kProfileEngine,
    };
    for (const auto& registered : strix::model_registry::load(argv[1])) {
        const auto tag = registered.profile_tag;
        if (tag.empty()) continue;
        require(tag == "gemma4" || std::ranges::any_of(engines, [&](const auto& engine) {
                    return engine.tag == tag || (tag == "hy4" && engine.tag == "hy4-hip");
                }), "profile registry entry must be covered: " + tag);
    }
    negative_fixtures();
    for (const auto& engine : engines) engine_tiers(engine);
    qwen_production();
    minimax_production();
    gemma4_production();
    const Ledger ledgers[] = {
        {"qwen", q::profile::turbo_gates},
        {"minimax-pair", mm::turbo_gates},
    };
    turbo_gates(engines, ledgers);
    for (const auto& [note, count] : notes)
        std::printf("note (not this rule) %s [%zu regime(s)]\n", note.c_str(), count);
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("profile tier superset: all engines PASS\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
}
