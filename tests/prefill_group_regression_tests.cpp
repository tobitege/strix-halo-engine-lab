// Host regressions for group admission; no device, model or HIP runtime required.
#include "strix/deepseek41_prefill.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/ds41_dense_plan.hpp"
#include <string>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace strix::serve;
namespace {
int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << name << '\n'; }
}
std::vector<GroupCandidate> prompts(std::uint32_t rows, std::uint32_t route = 0U) {
    return {{0U, rows, 0U, route}, {1U, rows, 1U, route}, {2U, rows, 2U, route}};
}
std::size_t planned(const std::vector<GroupCandidate>& c, PrefillGroupCapacity cap) {
    return plan_prefill_group(c, {}, {}, std::numeric_limits<double>::infinity(), cap).size();
}

void put_env(const char* name, const char* value) {  // value nullptr: unset
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
    strix::lever_environment_changed();
}
// The serve's group admission (apps/deepseek41_serve_main.cpp slot_prefill_options) asks the device prefill's own
// option resolver: every environment lever that group_decline_reason refuses must reach that decision, or the serve
// reserves group states (group_state_bytes in its memory room) that group_capacity() then never uses.
void resolved_option_tests() {
    using strix::deepseek41::DevicePrefill;
    const char* names[] = {"STRIX_DS41_FAST_PREFILL", "STRIX_DS41_FAST_ATTN", "STRIX_DS41_FAST_MOE", "STRIX_DS41_FAST_DENSE",
                           "STRIX_DS41_FAST_ENGRAM", "STRIX_DS41_FAST_SHARED", "STRIX_DS41_FAST_MOE_F16",
                           "STRIX_DS41_PREFILL_FP16_DENSE", "STRIX_DS41_PREFILL_BF16_ATTN", "STRIX_DS41_PREFILL_FP16_PROJ",
                           "STRIX_DS41_PROMPT_Q8_F16"};
    const auto clear = [&] { for (const char* n : names) put_env(n, nullptr); };
    const strix::deepseek41::PrefillOptions plain;
    const auto reason = [](const strix::deepseek41::PrefillOptions& o) {
        const char* r = DevicePrefill::group_decline_reason(o);
        return std::string(r ? r : "");
    };
    clear();
    check(DevicePrefill::group_options_supported(DevicePrefill::resolved_options(plain)), "resolved exact options group");
    put_env("STRIX_DS41_FAST_PREFILL", "1");
    {
        const auto r = DevicePrefill::resolved_options(plain);
        check(r.fast_attention && r.fast_attention_flash && r.fast_dense && r.fast_moe, "FAST bundle resolved");
        check(DevicePrefill::group_options_supported(r), "FAST bundle still groups");
    }
    clear();
    put_env("STRIX_DS41_PROMPT_Q8_F16", "1");
    {
        const auto r = DevicePrefill::resolved_options(plain);
        check(r.prompt_q8_f16 && DevicePrefill::group_options_supported(r), "prompt tile from env resolved and grouped");
    }
    clear();
    const struct { const char* env; const char* value; const char* reason; } declined[] = {
        {"STRIX_DS41_FAST_SHARED", "1", "shared-fast-group-unqualified"},
        {"STRIX_DS41_FAST_ENGRAM", "1", "engram-fast-flag-per-view"},
        {"STRIX_DS41_PREFILL_FP16_DENSE", "1", "fp16-solver-geometry-unpinned"},
    };
    for (const auto& d : declined) {
        put_env(d.env, d.value);
        // the request carries no lever: only the environment resolution sees it (the old serve copy did not)
        check(DevicePrefill::group_options_supported(plain), "request alone has no declining lever");
        check(reason(DevicePrefill::resolved_options(plain)) == d.reason, d.env);
        clear();
    }
    put_env("STRIX_DS41_FAST_MOE", "1");
    put_env("STRIX_DS41_FAST_MOE_F16", "1");
    check(reason(DevicePrefill::resolved_options(plain)) == "moe-f16-fast-group-unqualified", "FAST MoE FP16 from env declined");
    clear();
    strix::deepseek41::PrefillOptions req;
    req.fast_dense = true;
    req.fp16_min_rows = 77U;
    {
        const auto r = DevicePrefill::resolved_options(req);
        check(r.fast_dense && r.fp16_min_rows == 77U && !r.fast_moe, "request values kept");
    }
    put_env("STRIX_DS41_PREFILL_FP16_PROJ", "bogus");
    bool threw = false;
    try { (void)DevicePrefill::resolved_options(plain); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "malformed FP16_PROJ refused before construction");
    clear();
}

namespace pp = strix::prefill_plan;
namespace d4 = strix::ds41;
constexpr std::uint32_t d4_tile_rows = strix::deepseek41::kPromptTileRows;
// rules of every site: dense entry everywhere, q_b / o_a from 256 rows, FAST dense from 128 rows when `fast`, the
// explicit prompt tile on every q_a / kv / q_b call when `prompt` (the whole prompt's pin, as DevicePrefill::Impl::dense_plan)
std::vector<pp::DenseRule> rules(std::uint32_t ranks, bool fast, bool prompt = false) {
    std::vector<pp::DenseRule> r(std::size_t{ranks} * d4::kDenseSites);
    for (std::uint32_t k = 0; k < ranks; ++k)
        for (std::uint32_t s = 0; s < d4::kDenseSites; ++s) {
            auto& u = r[std::size_t{k} * d4::kDenseSites + s];
            u.fast = fast, u.fast_min_rows = 128U, u.k = 4096U;
            if (s == d4::kDenseQb || s == d4::kDenseOa) u.dense_min_rows = 256U;
            if (s == d4::kDenseOb) u.k_parts = 2U;
            u.prompt = prompt && (s == d4::kDenseQa || s == d4::kDenseKv || s == d4::kDenseQb);
        }
    return r;
}
pp::DensePlan plan(std::uint32_t rows, bool fast, bool split = false, std::span<const d4::DenseConeRows> cone = {}, std::uint32_t layers = 2U,
                   bool prompt = false) {
    d4::DenseRunGeometry g;
    g.rows = rows, g.window_rows = 8U, g.chunk_rows = 4096U, g.world = 2U, g.split = split, g.layers = layers, g.cone = cone;
    // the prompt tile's pin is the whole prompt's (`rows`: a fresh run is its whole prompt), never a call's
    const auto r = rules(2U, fast, prompt && pp::prompt_route_pin(true, rows, d4_tile_rows) == pp::PromptRoutePin::tile);
    return d4::plan_dense(g, r);
}
bool mismatch_of(std::initializer_list<const pp::DensePlan*> members, std::uint32_t rank, std::uint32_t layer, std::uint32_t site,
                 pp::DenseRoute* route = nullptr) {
    bool mismatch = false;
    const std::vector<const pp::DensePlan*> v(members);
    const auto r = pp::common_route(v, rank, layer, site, mismatch);
    if (route) *route = r;
    return mismatch;
}
void dense_plan_tests() {
    bool multi_chunk_rejected = false;
    try { (void)plan(4097U, true); }
    catch (const std::invalid_argument&) { multi_chunk_rejected = true; }
    check(multi_chunk_rejected, "multi-chunk plan must not expose only its first chunk");
    check(plan(4096U, true).at(0, 0, d4::kDenseQb).rows == 4096U, "single chunk boundary admitted");
    // the spec's counterexample: two 80-row members (TP form) keep the exact dense kernels although they sum to 160 rows
    const auto a80 = plan(80U, true), b80 = plan(80U, true), s160 = plan(160U, true);
    check(a80.at(0, 0, d4::kDenseQa).route == pp::DenseRoute::dense_exact, "80 rows: q_a exact under FAST");
    check(s160.at(0, 0, d4::kDenseQa).route == pp::DenseRoute::dense_fast, "160 rows alone: q_a FAST");
    pp::DenseRoute common{};
    check(!mismatch_of({&a80, &b80}, 0, 0, d4::kDenseQa, &common) && common == pp::DenseRoute::dense_exact,
          "group of 80 + 80: the members' route (exact), not the summed rows' (FAST)");
    check(pp::signature(a80) == pp::signature(plan(40U, true)), "40 and 80 rows share the dense class under FAST");
    check(pp::signature(a80) != pp::signature(plan(200U, true)), "80 and 200 rows: different classes under FAST");
    check(mismatch_of({&a80, &s160}, 0, 0, d4::kDenseQa), "80 + 160: mismatch (exact vs FAST)");
    const auto c200 = plan(200U, true), d300 = plan(300U, true);
    check(!mismatch_of({&c200, &d300}, 0, 0, d4::kDenseKv, &common) && common == pp::DenseRoute::dense_fast, "200 + 300: FAST (sum also above)");
    check(mismatch_of({&c200, &d300}, 0, 0, d4::kDenseQb), "q_b: 200 batch vs 300 dense differ");
    check(d300.at(1, 1, d4::kDenseQb).route == pp::DenseRoute::dense_fast && c200.at(1, 1, d4::kDenseQb).route == pp::DenseRoute::batch_exact,
          "q_b routes from dense_min_rows then the FAST threshold");
    // exact profile: the dense route does not depend on rows, every short / long member shares the class
    check(pp::signature(plan(80U, false)) == pp::signature(plan(200U, false)), "exact: 80 and 200 rows same q_a/kv class");
    // row split: window j on rank j % 2; a one-window member has no rows on rank 1 (empty site never constrains)
    std::vector<d4::DenseConeRows> none;
    d4::DenseRunGeometry g;
    g.rows = 20U, g.window_rows = 8U, g.world = 2U, g.split = true, g.layers = 1U;
    check(d4::dense_local_rows(g, 0U, 0U) == 12U && d4::dense_local_rows(g, 1U, 0U) == 8U, "split local rows 12 / 8");
    check(d4::dense_local_rows(g, 0U, 8U) == 4U && d4::dense_local_rows(g, 1U, 8U) == 8U && d4::dense_local_rows(g, 1U, 24U) == 0U,
          "split local rows from r0");
    const auto w1 = plan(8U, true, true), w2 = plan(16U, true, true);
    check(w1.at(1, 0, d4::kDenseQa).route == pp::DenseRoute::none && w2.at(1, 0, d4::kDenseQa).route == pp::DenseRoute::dense_exact,
          "one window: no rows on rank 1");
    check(pp::signature(w1) == pp::signature(w2), "8 and 16 rows (split) share the class");
    // the cone: solo rows of a decoder layer come from its own cone rows, not from the prompt's rows
    const std::vector<d4::DenseConeRows> cone{{0U, 0U}, {64U, 96U}};
    const auto k200 = plan(200U, true, false, cone);
    check(k200.at(0, 0, d4::kDenseQa).route == pp::DenseRoute::dense_fast, "encoder layer: 200 rows FAST");
    check(k200.at(0, 1, d4::kDenseQa).rows == 104U && k200.at(0, 1, d4::kDenseQa).route == pp::DenseRoute::dense_exact,
          "cone layer: q_a from o0 = 96 -> 104 rows, exact");
    check(k200.at(0, 1, d4::kDenseKv).rows == 136U && k200.at(0, 1, d4::kDenseKv).route == pp::DenseRoute::dense_fast,
          "cone layer: kv from k0 = 64 -> 136 rows, FAST");
    // K split is part of the arithmetic: a different part count never shares a call
    auto e80 = a80;
    e80.at(0, 0, d4::kDenseOb).k_parts = 1U;
    check(mismatch_of({&a80, &e80}, 0, 0, d4::kDenseOb), "o_b part count differs: mismatch");
    check(pp::signature(a80) != pp::signature(e80), "o_b part count is in the signature");
    // the 128 / 256 / 512 / 1024 sums of short members never change a member's route
    for (const std::uint32_t rows : {16U, 32U, 63U, 127U}) {
        const auto m = plan(rows, true);
        for (std::uint32_t s = 0; s < d4::kDenseSites; ++s) {
            const auto r = m.at(0, 0, s).route;
            check(r == pp::DenseRoute::dense_exact || r == pp::DenseRoute::batch_exact, "short member: exact route at every site");
        }
    }
    pp::DenseClassTable t;
    check(t.intern(pp::signature(a80)) == 0U && t.intern(pp::signature(c200)) == 1U && t.intern(pp::signature(plan(64U, true))) == 0U,
          "class table interns exact signatures");
    pp::DenseClassTable other_table;
    check(other_table.intern(pp::signature(c200)) == 0U, "independent tables alias ordinal zero for different plans");
    const auto hash = [](const pp::DensePlan& p) { return pp::fingerprint(std::span(&p, 1U)); };
    check(hash(a80) != hash(c200), "canonical fingerprint detects aliased ordinals with different effective routes");
    check(hash(a80) == hash(plan(64U, true)), "same arithmetic fingerprint despite different row counts");
    check(hash(a80) != hash(e80), "fingerprint includes K parts");
    auto changed = a80;
    changed.at(0, 0, d4::kDenseQa).k_offset += 32U;
    check(hash(a80) != hash(changed), "fingerprint includes K offset");
    changed = a80;
    changed.at(0, 0, d4::kDenseQa).k += 32U;
    check(hash(a80) != hash(changed), "fingerprint includes K width");
    changed = a80;
    changed.at(0, 0, d4::kDenseQa).accumulate = true;
    check(hash(a80) != hash(changed), "fingerprint includes accumulation policy");
    check(pp::fingerprint(std::vector{a80, c200}) != pp::fingerprint(std::vector{c200, a80}),
          "fingerprint includes every member in order");
    (void)none;
}
// The explicit prompt tile (STRIX_DS41_PROMPT_Q8_F16) in the route plan: its route is pinned by the WHOLE prompt's
// rows (prompt_route_pin), never by a call's: a prompt of at least the tile's 256 rows runs it on every q_a / kv / q_b
// call (short windows, cone tails and q_b chunks under dense_min_rows included), a shorter prompt never. A group runs
// the tile only where every member took it and withholds it where none did, so summed short members (200 + 200 = 400
// rows) keep their solo route. o_a / o_b never take it.
pp::DensePlan prompt_plan(std::uint32_t rows, bool fast, bool split = false, std::span<const d4::DenseConeRows> cone = {}) {
    return plan(rows, fast, split, cone, 2U, true);
}
void prompt_tile_tests() {
    using pp::DenseRoute;
    check(std::string(pp::route_name(DenseRoute::prompt_tile)) == "prompt_q8_f16_tile", "prompt tile route is named");
    pp::DenseRule rule;
    rule.prompt = true, rule.fast = true, rule.fast_min_rows = 128U;
    check(rule.route(1U) == DenseRoute::prompt_tile && rule.route(255U) == DenseRoute::prompt_tile &&
              rule.route(4096U) == DenseRoute::prompt_tile, "a pinned site takes the tile whatever the call's rows");
    check(rule.route(0U) == DenseRoute::none, "no rows: no call");
    rule.dense = false;
    check(rule.route(4096U) == DenseRoute::batch_exact, "no dense entry: no tile");
    rule.dense = true, rule.dense_min_rows = 512U;
    check(rule.route(8U) == DenseRoute::prompt_tile, "pinned: a call under dense_min_rows (a q_b chunk) takes the tile");
    rule.prompt = false;
    check(rule.route(300U) == DenseRoute::batch_exact && rule.route(512U) == DenseRoute::dense_fast, "unpinned: the selector");
    rule = {};
    check(rule.route(4096U) == DenseRoute::dense_exact, "the tile is off unless the rule claims it");
    // the pin: from the whole prompt's rows only
    check(pp::prompt_route_pin(true, 255U, 256U) == pp::PromptRoutePin::off && pp::prompt_route_pin(true, 256U, 256U) == pp::PromptRoutePin::tile,
          "pin from the tile's rows of the whole prompt");
    check(pp::prompt_route_pin(false, 4096U, 256U) == pp::PromptRoutePin::off && pp::prompt_route_pin(true, 0U, 256U) == pp::PromptRoutePin::off,
          "no lever or no prompt: off");
    for (const bool fast : {false, true}) {
        const auto p200 = prompt_plan(200U, fast), q200 = prompt_plan(200U, fast), p300 = prompt_plan(300U, fast), p400 = prompt_plan(400U, fast);
        const auto below = fast ? DenseRoute::dense_fast : DenseRoute::dense_exact;
        check(p300.at(0, 0, d4::kDenseQa).route == DenseRoute::prompt_tile && p300.at(0, 0, d4::kDenseKv).route == DenseRoute::prompt_tile &&
              p300.at(0, 0, d4::kDenseQb).route == DenseRoute::prompt_tile, "300 rows: q_a / kv / q_b take the tile");
        check(p300.at(0, 0, d4::kDenseOa).route != DenseRoute::prompt_tile && p300.at(0, 0, d4::kDenseOb).route != DenseRoute::prompt_tile,
              "o_a / o_b never take the tile");
        check(p200.at(0, 0, d4::kDenseQa).route == below && p200.at(0, 0, d4::kDenseQb).route == DenseRoute::batch_exact,
              "200 rows: below the tile keeps the selector's route");
        DenseRoute common{};
        check(!mismatch_of({&p200, &q200}, 0, 0, d4::kDenseQa, &common) && common == below,
              "200 + 200: the members' route, not the 400-row sum's tile");
        check(p400.at(0, 0, d4::kDenseQa).route == DenseRoute::prompt_tile, "400 rows alone would take the tile");
        check(!mismatch_of({&p300, &p400}, 0, 0, d4::kDenseQa, &common) && common == DenseRoute::prompt_tile, "300 + 400: the tile");
        check(mismatch_of({&p200, &p300}, 0, 0, d4::kDenseQa), "200 + 300: tile vs selector mismatch");
        check(pp::signature(p200) != pp::signature(p300), "200 and 300 rows: different classes with the tile");
        check(pp::signature(p300) == pp::signature(p400), "300 and 400 rows: one tile class");
        check(pp::signature(p300) != pp::signature(plan(300U, fast)), "the tile is in the arithmetic signature");
        const auto hash = [](const pp::DensePlan& p) { return pp::fingerprint(std::span(&p, 1U)); };
        check(hash(p300) != hash(plan(300U, fast)), "the rank handshake fingerprint carries the tile");
        check(hash(p200) == hash(plan(200U, fast)), "below the tile on every site: the same arithmetic as without it");
    }
    // without the tile the 200 / 300 FAST members share one class (the tile is what splits them)
    check(plan(200U, true).at(0, 0, d4::kDenseQa).route == plan(300U, true).at(0, 0, d4::kDenseQa).route &&
              prompt_plan(200U, true).at(0, 0, d4::kDenseQa).route != prompt_plan(300U, true).at(0, 0, d4::kDenseQa).route,
          "FAST alone: q_a of 200 and 300 rows share the route; the tile splits them");
    // cone tails: a decoder layer's rows come from its cone; the whole prompt (300 rows) pinned the tile, so they take it
    const std::vector<d4::DenseConeRows> cone{{0U, 0U}, {64U, 296U}};
    const auto k300 = prompt_plan(300U, true, false, cone);
    check(k300.at(0, 0, d4::kDenseQa).route == DenseRoute::prompt_tile, "encoder layer: 300 rows tile");
    check(k300.at(0, 1, d4::kDenseQa).rows == 4U && k300.at(0, 1, d4::kDenseQa).route == DenseRoute::prompt_tile,
          "cone layer: q_a 4 rows of a pinned prompt on the tile");
    check(k300.at(0, 1, d4::kDenseKv).rows == 236U && k300.at(0, 1, d4::kDenseKv).route == DenseRoute::prompt_tile,
          "cone layer: kv 236 rows of a pinned prompt on the tile");
    // row split: each rank plans its own local rows, the pin is the whole prompt's (400: 200 local rows per rank, tile)
    const auto s600 = prompt_plan(600U, true, true), s400 = prompt_plan(400U, true, true), s200 = prompt_plan(200U, true, true);
    check(s600.at(0, 0, d4::kDenseQa).route == DenseRoute::prompt_tile && s600.at(1, 0, d4::kDenseQa).route == DenseRoute::prompt_tile,
          "split 600: both ranks on the tile");
    check(s400.at(0, 0, d4::kDenseQa).route == DenseRoute::prompt_tile && s400.at(1, 0, d4::kDenseQa).route == DenseRoute::prompt_tile,
          "split 400: 200 local rows per rank, pinned by the 400-row prompt");
    check(s200.at(0, 0, d4::kDenseQa).route != DenseRoute::prompt_tile && s200.at(1, 0, d4::kDenseQa).route != DenseRoute::prompt_tile,
          "split 200: below the tile on both ranks");
}

// The whole-prompt route pin of one sequence (strix/prefill_dense_plan.hpp PromptRouteSequence, DevicePrefill::
// set_prompt_rows / import_state / export_state). Identity invariant: the continuation of a cached prefix of a prompt
// (or any other cut of it into pieces) runs, on every row, the route of the uncached whole prompt with the same
// setting, so its tokens, logits and state equal that run's bit for bit (the device cells check the bits; here: the
// route of every piece == the whole prompt's).
void prompt_route_sequence_tests() {
    using Pin = pp::PromptRoutePin;
    constexpr std::uint32_t tile = d4_tile_rows;
    for (const std::uint64_t total : {8ULL, 200ULL, 255ULL, 256ULL, 300ULL, 600ULL, 4096ULL}) {
        const Pin whole = pp::prompt_route_pin(true, total, tile);
        {   // uncached whole prompt: one run
            pp::PromptRouteSequence q;
            check(q.begin(true, tile, 0U, total) == whole, "whole prompt: the pin of its rows");
        }
        // every cut into two pieces: each piece runs the whole prompt's pin
        for (std::uint64_t cut = 8U; cut < total; cut += total > 600U ? 136U : 8U) {
            pp::PromptRouteSequence q;
            q.declare(total);
            const Pin first = q.begin(true, tile, 0U, cut);
            const Pin second = q.begin(true, tile, cut, total - cut);
            if (first != whole || second != whole) check(false, "split invariance: a piece runs another route than the whole prompt");
            // cache hit at `cut`: the stored state carries the pin of the prompt that computed it (here the same
            // prompt's), the continuation declares the whole prompt and keeps the state's pin
            pp::PromptRouteSequence r;
            r.import(first);
            r.declare(total);
            if (r.begin(true, tile, cut, total - cut) != whole) check(false, "cache hit: the continuation runs the stored pin");
        }
        // the per-piece hazard the declaration removes: a first piece below the tile run on its own rows
        if (whole == Pin::tile) {
            pp::PromptRouteSequence q;
            check(q.begin(true, tile, 0U, 8U) == Pin::off, "undeclared: a lone 8-row run is its own (unpinned) prompt");
        }
    }
    // a state computed under another pin is never continued: the cache files it under that pin (a miss), and the
    // sequence refuses it if handed over anyway
    {
        pp::PromptRouteSequence q;
        q.import(Pin::off);  // e.g. a 200-row prompt's state at 128 rows
        q.declare(600U);
        bool threw = false;
        try { (void)q.begin(true, tile, 128U, 472U); } catch (const std::logic_error&) { threw = true; }
        check(threw, "pin mismatch: off state + tile prompt refused (never a mixed route)");
        pp::PromptRouteSequence r;
        r.import(Pin::tile);
        r.declare(200U);
        threw = false;
        try { (void)r.begin(true, tile, 128U, 72U); } catch (const std::logic_error&) { threw = true; }
        check(threw, "pin mismatch: tile state + short prompt refused");
    }
    {   // a declared prompt shorter than its pieces is a caller error
        pp::PromptRouteSequence q;
        q.declare(100U);
        bool threw = false;
        try { (void)q.begin(true, tile, 0U, 300U); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "declared prompt shorter than the run refused");
    }
    {   // a declaration is consumed by one run; the continuation keeps the sequence's pin
        pp::PromptRouteSequence q;
        q.declare(600U);
        check(q.begin(true, tile, 0U, 64U) == Pin::tile && q.begin(true, tile, 64U, 64U) == Pin::tile && q.pin() == Pin::tile,
              "continuation keeps the first run's pin");
        check(q.begin(true, tile, 0U, 64U) == Pin::off, "a new fresh sequence without a declaration: its own rows");
    }
    {   // =0 restores everything: no lever, no pin, whatever the rows or the declaration; a tile state cannot continue
        pp::PromptRouteSequence q;
        q.declare(4096U);
        check(q.begin(false, tile, 0U, 4096U) == Pin::off && q.begin(false, tile, 4096U, 8U) == Pin::off, "lever off: no pin");
        pp::PromptRouteSequence r;
        r.import(Pin::tile);
        bool threw = false;
        try { (void)r.begin(false, tile, 256U, 8U); } catch (const std::logic_error&) { threw = true; }
        check(threw, "lever off: a tile state is not continued on another route");
    }
    // the DS41 options: the explicit lever (not under the FP16 backend) and the tile's rows
    using strix::deepseek41::DevicePrefill;
    strix::deepseek41::PrefillOptions o;
    check(DevicePrefill::prompt_route_of(o, 4096U) == 0U, "default (EXACT): no pin");
    o.prompt_q8_f16 = true;
    check(DevicePrefill::prompt_route_of(o, 255U) == 0U && DevicePrefill::prompt_route_of(o, 256U) == 1U, "lever: pin from 256 rows");
    o.fp16_dense = true;
    check(DevicePrefill::prompt_route_of(o, 4096U) == 0U, "FP16 backend wins: no pin");
}
void qualification_tests() {
    PrefillGroupCapacity cap;
    cap.members = 8U;
    cap.fast = true;
    PrefillGroupPolicy policy;
    auto q = qualify_fast(cap, policy, false);
    check(q.members == 0U && std::string(q.reason) == "pending-group-fast-identity", "FAST unqualified: solo with its reason");
    check(qualify_fast(cap, policy, true).members == 8U, "FAST qualified: groups");
    const auto env_auto = [](const char* k) { return std::string(k) == "STRIX_SERVE_PREFILL_GROUP" ? std::string("auto") : std::string(); };
    const auto p_auto = PrefillGroupPolicy::from_env(env_auto);
    check(p_auto.explicit_mode && qualify_fast(cap, p_auto, false).members == 8U, "FAST with explicit auto: groups");
    cap.fast = false;
    check(qualify_fast(cap, policy, false).members == 8U, "exact capacity unchanged");
    // a capacity with a pending arm (the DS41 prompt tile: strix::ds41::kGroupPromptTileQualified) groups only on request
    static_assert(!strix::ds41::kGroupPromptTileQualified, "the prompt tile group identity runs on a device first");
    static_assert(strix::ds41::kGroupContractVersion == 4U, "the tile route is part of the rank handshake");
    cap.fast = true;
    cap.group_requires_request = true;
    q = qualify_fast(cap, policy, true);
    check(q.members == 0U && std::string(q.reason) == "pending-group-fast-identity", "pending arm: solo despite the family qualification");
    check(qualify_fast(cap, p_auto, true).members == 8U, "pending arm with explicit auto: groups");
    check(cap.for_schedule(false, false, false).members == 0U && cap.for_schedule(false, false, true).members == 8U,
          "the scheduler applies the same request rule");
    cap.group_requires_request = false;
    cap.fast = false;
    // dense route classes in the planner: a different class (bits 8+) ends the group, the solo class never groups
    PrefillGroupCapacity c2;
    c2.rejected_class_mask = 0x80000000U;
    std::vector<GroupCandidate> v{{0U, 20U, 0U, 1U << 8}, {1U, 20U, 1U, 1U << 8}, {2U, 20U, 2U, 2U << 8}, {3U, 20U, 3U, 1U << 8}};
    check(planned(v, c2) == 2U, "dense class change ends the group (no skipping)");
    std::vector<GroupCandidate> solo{{0U, 20U, 0U, 0x80000000U}, {1U, 20U, 1U, 0x80000000U}};
    check(planned(solo, c2) == 1U, "unrepresented dense class stays solo");
}
}
int main() {
    PrefillGroupCapacity cap;
    cap.rows = 32U;
    check(planned(prompts(20U), cap) == 1U, "32-row device: two 20-row prompts stay solo");
    cap.rows = 40U;
    check(planned(prompts(20U), cap) == 2U, "total row boundary admits two");
    cap = {};
    cap.members = 2U;
    check(planned(prompts(20U), cap) == 2U, "allocated member count");
    cap = {};
    cap.member_rows = 19U;
    check(planned(prompts(20U), cap) == 1U, "member storage bound");
    cap = {};
    cap.window_rows = 8U;
    cap.windows = 5U;
    check(planned(prompts(20U), cap) == 1U, "partial windows count per member");
    cap.windows = 6U;
    check(planned(prompts(20U), cap) == 2U, "six windows admit two partial members");
    cap = {};
    cap.window_rows = 8U;
    cap.split_class_mask = 1U;
    cap.local_rows = 23U;
    check(planned(prompts(20U, 1U), cap) == 1U, "owner restarts: 12+12 local rows exceed 23");
    cap.local_rows = 24U;
    check(planned(prompts(20U, 1U), cap) == 2U, "both rank bounds: 24 local rows fit");
    check(planned(prompts(20U), cap) == 1U, "unsplit members each consume all local rows");
    check(cap.local_count(17U, 1U) == 9U && cap.window_count(17U) == 3U,
          "partial terminal window retains rank zero ownership");
    cap = {};
    cap.rejected_class_mask = 4U;
    check(planned(prompts(20U, 4U), cap) == 1U, "matching dense classes still stay solo");
    cap.members = 0U;
    check(planned(prompts(20U), cap) == 1U, "unsupported options retain solo");

    using strix::deepseek41::DevicePrefill;
    strix::deepseek41::PrefillOptions options;
    check(DevicePrefill::group_options_supported(options), "exact options supported");
    // GRPFAST: the FAST levers and the BF16 / f16wmma attention group (per-member routes and mirrors); FP16 hipBLASLt stays solo
    options.bf16_attention = true;
    check(DevicePrefill::group_options_supported(options), "BF16 attention groups");
    options = {}; options.fp16_dense = true;
    check(!DevicePrefill::group_options_supported(options), "FP16 group declined");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "fp16-solver-geometry-unpinned", "FP16 decline names its cause");
    options = {}; options.fast_dense = true;
    check(DevicePrefill::group_options_supported(options), "FAST dense groups");
    options = {}; options.fast_attention = true; options.fast_attention_flash = true;
    check(DevicePrefill::group_options_supported(options), "flash groups");
    options = {}; options.fast_attention = true;
    check(DevicePrefill::group_options_supported(options), "f16wmma attention groups");
    options = {}; options.fast_moe = true;
    check(DevicePrefill::group_options_supported(options), "FAST MoE groups");
    options = {}; options.fast_dense = true; options.fast_moe = true; options.fast_attention = true; options.fast_attention_flash = true;
    check(DevicePrefill::group_options_supported(options), "FAST profile groups");
    options = {}; options.trace = true;
    check(!DevicePrefill::group_options_supported(options), "trace group declined");
    options = {}; options.quality_head_rows = 2U;
    check(!DevicePrefill::group_options_supported(options), "multirow quality head declined");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "diagnostic-output-not-segmented", "diagnostic decline names its cause");
    // FAST Engram: one overflow flag per view, a group view spans members (PROVISIONAL decline until a per-row flag)
    options = {}; options.fast_dense = true; options.fast_moe = true; options.fast_engram = true;
    check(!DevicePrefill::group_options_supported(options), "FAST Engram group declined");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "engram-fast-flag-per-view", "FAST Engram decline names its cause");
    options = {}; options.fast_shared = true;
    check(!DevicePrefill::group_options_supported(options), "FAST shared expert group declined");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "shared-fast-group-unqualified", "FAST shared decline names its cause");
    options = {}; options.fast_moe = true; options.fast_moe_f16 = true;
    check(!DevicePrefill::group_options_supported(options), "FAST MoE FP16 operands group declined");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "moe-f16-fast-group-unqualified", "FAST MoE FP16 decline names its cause");
    // the explicit prompt tile groups by the route plan (its own rows rule, prompt_tile_tests); FP16 hipBLASLt still wins
    options = {}; options.prompt_q8_f16 = true;
    check(DevicePrefill::group_options_supported(options), "prompt tile groups by the route plan");
    options.fast_dense = true; options.fast_moe = true; options.fast_attention = true; options.fast_attention_flash = true;
    check(DevicePrefill::group_options_supported(options), "prompt tile with the FAST levers groups");
    options = {}; options.prompt_q8_f16 = true; options.fp16_dense = true;
    check(std::string(DevicePrefill::group_decline_reason(options)) == "fp16-solver-geometry-unpinned", "prompt tile + FP16: FP16 decline");
    options = {}; options.prompt_q8_f16 = true; options.fast_shared = true;
    check(std::string(DevicePrefill::group_decline_reason(options)) == "shared-fast-group-unqualified", "prompt tile keeps other declines");
    // q_b's RoPE image runs ahead of the tile from the FAST dense rows: above the 256 tile rows it would split a tile route
    options = {}; options.prompt_q8_f16 = true; options.fast_dense = true;
    put_env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "4096");
    check(std::string(DevicePrefill::group_decline_reason(options)) == "prompt-tile-rope-image-rows", "RoPE image rows above the tile: solo");
    options.prompt_q8_f16 = false;
    check(DevicePrefill::group_options_supported(options), "FAST dense rows alone still group");
    options.prompt_q8_f16 = true; options.fast_dense = false;
    check(DevicePrefill::group_options_supported(options), "no FAST dense: no RoPE image, the tile groups");
    put_env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "256");
    options.fast_dense = true;
    check(DevicePrefill::group_options_supported(options), "RoPE image rows at the tile rows: groups");
    put_env("STRIX_DS41_FAST_DENSE_MIN_ROWS", nullptr);
    resolved_option_tests();
    dense_plan_tests();
    prompt_tile_tests();
    prompt_route_sequence_tests();
    qualification_tests();

    PrefillGroupPolicy policy;
    policy.short_rows = 0U;
    check(!policy.groups() && policy.storage_rows(4096U) == 0U, "zero threshold disables allocation");
    policy.short_rows = 1U;
    check(!policy.groups() && policy.storage_rows(4096U) == 0U, "exclusive threshold one has no members");
    policy.short_rows = 64U;
    check(policy.storage_rows(32U) == 32U, "member allocation bounded by context");
    check(policy.storage_rows(4096U) == 63U, "exclusive threshold is distinct from storage");
    check(policy.describe().find("prefill_group: auto") != std::string::npos &&
          policy.describe().find("device eligibility/capacity pending") != std::string::npos,
          "inspection reports requested policy without claiming device admission");
    bool invalid = false;
    try {
        (void)PrefillGroupPolicy::from_env([](const char* key) {
            return std::string(key) == "STRIX_SERVE_PREFILL_GROUP" ? std::string("bad") : std::string();
        });
    } catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "bad grouping policy rejected before inspection exits");

    struct Waiting { unsigned rows; std::uint32_t overtakes; };
    std::vector<Waiting> waiting{{100U, 0U}};
    for (unsigned i = 0; i < 7U; ++i) waiting.push_back({20U, 0U});
    const auto size = [](const Waiting& q) { return q.rows; };
    const auto skips = [](Waiting& q) -> std::uint32_t& { return q.overtakes; };
    const auto first = select_waiting(waiting, true, size, skips);
    check(first == 1U, "short-first head overtakes the long owner");
    std::vector<std::uint64_t> selected{1U, 2U, 3U, 4U, 5U, 6U, 7U};
    limit_prefill_overtakes(selected, waiting, skips);
    check(selected.size() == 7U && waiting[0].overtakes == 7U, "all seven real overtakes charged");
    for (std::size_t i = 1; i < waiting.size(); ++i) waiting[i].overtakes = 0U;
    check(select_waiting(waiting, true, size, skips) == 1U, "eighth short selection admitted");
    selected = {1U, 2U, 3U, 4U, 5U, 6U, 7U};
    limit_prefill_overtakes(selected, waiting, skips);
    check(selected.size() == 1U && waiting[0].overtakes == 8U, "companions cannot cross starvation bound");
    check(select_waiting(waiting, true, size, skips) == 0U, "protected long owner selected next");
    check(waiting[1].overtakes == 0U, "selected group owners are not charged");
    if (failures != 0) return 1;
    std::cout << "prefill group regressions passed\n";
}
