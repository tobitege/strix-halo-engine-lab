// pair::partition::resolve: one declared model, a declared cluster of 2 .. N ranks, the partition per phase and regime.
// Synthetic specifications only (no GPU, no measured claim): the checks are the rules the cost model must keep.
#include "strix/pair/partition.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
namespace pt = strix::pair::partition;
namespace sp = strix::pair::split;
namespace tp = strix::pair::tp;

// A dense model whose every projection divides by columns (exact gathers) and fits one rank.
pt::Spec dense() {
    pt::Spec m;
    m.name = "dense";
    m.layers = 64U;
    m.width = 5376U;
    m.resident_bytes = 16e9;
    m.mixer_bytes = 60e6;
    m.mixer_units = 16U;
    m.state_bytes_per_context_row = 2.0 * 4.0 * 128.0 * 2.0;
    m.dense_bytes = 160e6;
    m.dense_units = 84U;
    m.head_bytes = 0.7e9;
    m.vocab_units = 64U;
    m.join_bytes_per_row = 5376.0 * 4.0;
    m.seam_bytes_per_row = 5376.0 * 4.0;
    m.state_bytes_per_row = 64.0 * 2.0 * 4.0 * 128.0 * 2.0;
    m.mixer_ms_per_row = 0.004;
    m.ffn_ms_per_row = 0.008;
    m.fixed_ms_per_layer = 0.02;
    m.rows_invariant = true;
    m.keys_state_invariant = true;
    return m;
}
// A routed-expert model that fits one rank: top 8 of 256 experts per row, recurrent + attention mixers, a drafter head.
pt::Spec routed_small() {
    pt::Spec m;
    m.name = "routed-small";
    m.layers = 40U;
    m.width = 2048U;
    m.resident_bytes = 20e9;
    m.mixer_bytes = 18e6;
    m.mixer_units = 16U;
    m.state_bytes_per_context_row = 2.0 * 2.0 * 256.0 * 2.0 / 4.0;
    m.state_fixed_bytes = 0.5e6;
    m.experts = 256U;
    m.top_k = 8U;
    m.expert_bytes = 1.6e6;
    m.shared_expert_bytes = 1.6e6;
    m.head_bytes = 0.3e9;
    m.vocab_units = 64U;
    m.join_bytes_per_row = 2048.0 * 2.0;
    m.seam_bytes_per_row = 20496.0;
    m.state_bytes_per_row = 40.0 * 2048.0;
    m.mixer_ms_per_row = 0.002;
    m.ffn_ms_per_row = 0.004;
    m.fixed_ms_per_layer = 0.05;
    m.drafter = true;
    m.draft_ms = 3.0;
    m.rows_invariant = true;
    m.keys_state_invariant = true;
    return m;
}
// A routed-expert model that needs two ranks: its pair is its reference (partial sums folded in rank order).
pt::Spec routed_large() {
    pt::Spec m;
    m.name = "routed-large";
    m.layers = 60U;
    m.width = 6144U;
    m.resident_bytes = 150e9;
    m.mixer_bytes = 150e6;
    m.mixer_units = 32U;
    m.state_bytes_per_context_row = 2.0 * 2.0 * 128.0 * 2.0;
    m.experts = 128U;
    m.top_k = 4U;
    m.expert_bytes = 18e6;
    m.shared_expert_bytes = 18e6;
    m.head_bytes = 1.2e9;
    m.vocab_units = 64U;
    m.join_bytes_per_row = 6144.0 * 4.0;
    m.join = sp::Join::reduce;
    m.expert_join = sp::Join::reduce;
    m.reduce_reference_world = 2U;
    m.seam_bytes_per_row = 6144.0 * 4.0;
    m.state_bytes_per_row = 60.0 * 2.0 * 2.0 * 128.0 * 2.0;
    m.mixer_ms_per_row = 0.01;
    m.ffn_ms_per_row = 0.02;
    m.fixed_ms_per_layer = 0.05;
    return m;
}
pt::Cluster cluster(std::size_t ranks, pt::Graph graph, double memory = 110e9) {
    pt::Cluster c;
    c.rates.assign(ranks, 243e6);
    c.memory_bytes.assign(ranks, memory);
    c.link = tp::TripCost{0.034, 3.5e6};
    c.graph = graph;
    return c;
}
const pt::Partition& form(const pt::Decision& d, pt::Form f) { return d.all[static_cast<std::size_t>(f)]; }
bool covers(const pt::Partition& p, std::uint32_t layers) {
    if (p.groups.empty()) return false;
    if (p.form == pt::Form::replica || p.form == pt::Form::rows) {
        for (const auto& g : p.groups) if (g.layer_begin != 0U || g.layer_end != layers || g.ranks.size() != 1U) return false;
        return true;
    }
    std::uint32_t at = 0;
    for (const auto& g : p.groups) {
        if (g.layer_begin != at || g.layer_end <= at || g.ranks.empty()) return false;
        at = g.layer_end;
    }
    return at == layers;
}

void test_even_cuts() {
    check(pt::even_cuts(40U, 2U) == std::vector<std::uint32_t>{20U}, "40 layers, 2 stages: 20 | 20");
    check(pt::even_cuts(62U, 4U) == (std::vector<std::uint32_t>{15U, 31U, 47U}), "62 layers, 4 stages: the remainder goes before the last stage");
    check(pt::even_cuts(45U, 3U) == (std::vector<std::uint32_t>{15U, 30U}), "45 layers, 3 stages");
    check(pt::even_cuts(7U, 1U).empty(), "one stage: no cut");
}

void test_resident_expert_stage() {
    const auto model = routed_large();
    const pt::Query q;
    const auto stages = pt::stages(model, q, true);
    check(stages.size() == 2U * model.layers + 1U && stages[1].axis == sp::Axis::slots && stages[1].resident &&
          stages[1].join == sp::Join::reduce, "split weights use one resident expert stage with a reduce join");
    const auto c = cluster(2U, pt::Graph::mesh);
    const auto decision = pt::resolve(model, c, q, 2U);
    const auto& p = form(decision, pt::Form::tensor);
    check(p.admissible && p.exact && p.trips == 2U * model.layers + 1U,
          "the pair-reference fold is EXACT and has one expert exchange per layer plus mixer and head joins");
}

void test_decode_rules() {
    pt::Query one;   // one request, one row per token
    one.context_rows = 8192U;
    for (const std::uint32_t n : {2U, 3U, 4U}) {
        const auto c = cluster(n, n == 4U ? pt::Graph::ring : pt::Graph::mesh);
        // One decode row is latency bound: every join of a tensor split is at least one link latency, so its gain over
        // one rank stays far from the rank count; a layer line only adds its hops.
        const auto small = pt::resolve(routed_small(), c, one, n);
        const auto& st = form(small, pt::Form::tensor);
        const auto& s1 = form(small, pt::Form::single);
        check(small.chosen.exact && s1.admissible, "routed model, one decode row: an exact choice, one rank is admissible");
        check(st.trips >= 2U * 40U && st.link_ms >= double(st.trips) * c.link.latency_ms, "one row: every join pays the link latency");
        check(s1.ms / st.ms < 0.75 * double(n), "one row: the tensor gain stays far below the rank count");
        check(!form(small, pt::Form::layers).admissible || form(small, pt::Form::layers).ms >= s1.ms, "a layer line never speeds up one decode row");
        // Several ready requests on ranks that each hold the model: replicas, nothing crosses the link.
        pt::Query many = one;
        many.ready_requests = 8U;
        const auto rep = pt::resolve(routed_small(), c, many, n);
        const auto& rp = form(rep, pt::Form::replica);
        check(rp.admissible && rp.exact && rp.link_bytes == 0.0 && rp.trips == 0U && covers(rp, 40U), "ready requests on whole-model ranks: replicas, nothing on the link");
        check(rp.ms < form(rep, pt::Form::single).ms && rep.chosen.form != pt::Form::single, "replicas beat one rank serving every request");
        // A model that does not fit one rank has no single and no replica form.
        const auto large = pt::resolve(routed_large(), c, many, n);
        check(!form(large, pt::Form::single).admissible && !form(large, pt::Form::replica).admissible, "split weights: no single, no replica");
        if (n != 3U) check(large.chosen.admissible && large.chosen.exact && covers(large.chosen, 60U), "split weights: an exact multi-rank partition is chosen");
        if (n == 2U) check(large.chosen.form == pt::Form::tensor && !form(large, pt::Form::layers).exact, "two ranks: the pair fold is the reference, one-rank layers are not");
        if (n == 3U) {
            check(!form(large, pt::Form::tensor).exact && !form(large, pt::Form::tensor).admissible, "three-rank fold order: a new identity, not EXACT");
            check(!large.chosen.admissible, "a pair-reference model has no EXACT form on three ranks");
            pt::Query fast3 = many;
            fast3.allow_fast = true;
            const auto l3 = pt::resolve(routed_large(), c, fast3, n);
            check(l3.chosen.admissible && !l3.chosen.exact && covers(l3.chosen, 60U), "three ranks under FAST: a partition with its own identity");
        }
        if (n == 4U) {
            const auto& g = form(large, pt::Form::grouped);
            check(g.admissible && g.exact && g.groups.size() == 2U && g.groups[0].ranks.size() == 2U, "four ranks: two pairs, each folds as the reference pair");
            pt::Query fast = many;
            fast.allow_fast = true;
            const auto lf = pt::resolve(routed_large(), c, fast, n);
            check(form(lf, pt::Form::tensor).admissible && form(lf, pt::Form::tensor).trips > g.trips, "a ring join over four ranks relays: more exchanges than the pairs");
            const auto rot = form(lf, pt::Form::rotated);
            check(rot.admissible ? !rot.exact : !rot.reason.empty(), "rotation without the row-invariance trait is FAST or refused");
        }
    }
    // A verify window on a whole-model pair: the rows divide by position when the binder states the invariances.
    pt::Query verify = one;
    verify.rows = 8U;
    const auto c2 = cluster(2U, pt::Graph::mesh);
    const auto v = pt::resolve(routed_small(), c2, verify, 2U);
    const auto& rows = form(v, pt::Form::rows);
    check(rows.admissible && rows.exact && rows.trips == 2U && rows.link_bytes > 0.0 && covers(rows, 40U), "verify window: rows over the pair, one verdict and one commit");
    check(rows.ms < form(v, pt::Form::single).ms * 0.95, "eight verify rows of a routed model: two halves beat one rank");
    auto unproven = routed_small();
    unproven.keys_state_invariant = false;
    check(!form(pt::resolve(unproven, c2, verify, 2U), pt::Form::rows).admissible, "rows without the invariance traits: refused under EXACT");
    verify.allow_fast = true;
    const auto fr = form(pt::resolve(unproven, c2, verify, 2U), pt::Form::rows);
    check(fr.admissible && !fr.exact, "rows without the traits: a FAST form");
    const auto c3 = cluster(3U, pt::Graph::mesh);
    pt::Query v3 = one;
    v3.rows = 12U;
    const auto r3 = form(pt::resolve(routed_small(), c3, v3, 3U), pt::Form::rows);
    check(r3.admissible && r3.trips == 4U && r3.groups.size() == 3U, "rows over three ranks: a causal chain");
    // A dense model: every decode row reads every weight, so two ranks halve the read; exact gathers.
    const auto d2 = pt::resolve(dense(), c2, one, 2U);
    check(form(d2, pt::Form::tensor).exact && form(d2, pt::Form::tensor).compute_ms < form(d2, pt::Form::single).ms, "dense decode: the tensor split divides the read");
}

void test_measured_gain() {
    pt::Spec m;
    m.layers = 2U;
    m.dense_bytes = 1.0e6;
    m.dense_units = 2U;
    m.join_bytes_per_row = 125000.0;
    pt::Cluster c{{1.0e6, 1.0e6}, {}, {0.40625, 1.0e6}};
    const auto win = pt::resolve(m, c, {}, 2U);
    const auto& tensor = form(win, pt::Form::tensor);
    check(tensor.admissible && tensor.exact && win.chosen.form == pt::Form::tensor &&
          tensor.ms > 0.95 * form(win, pt::Form::single).ms, "a measured sub-5-percent gain selects tensor");
    c.link_rate_uncertainty = 0.125;
    const auto uncertain = pt::resolve(m, c, {}, 2U);
    check(!form(uncertain, pt::Form::tensor).admissible && uncertain.chosen.form == pt::Form::single,
          "link uncertainty can erase the tensor win");
    c.link_rate_uncertainty = 0.0;
    c.link.latency_ms = 0.4375;
    const auto tie = pt::resolve(m, c, {}, 2U);
    check(!form(tie, pt::Form::tensor).admissible && tie.chosen.form == pt::Form::single, "a tie stays on one rank");
}

void test_grouped_bounds() {
    pt::Query q;
    q.ready_requests = 4U;
    q.allow_fast = true;
    // Unequal rates: every group still keeps a layer and the groups cover the model in order.
    auto c = cluster(5U, pt::Graph::line);
    c.rates = {100e6, 100e6, 1e6, 1e6, 1e6};
    auto m = routed_large();
    m.layers = 10U;
    const auto g = form(pt::resolve(m, c, q, 5U), pt::Form::grouped);
    check(g.groups.size() == 3U && covers(g, 10U), "five unequal ranks: three groups, each with layers");
    m.layers = 2U;
    auto c6 = cluster(6U, pt::Graph::ring);
    const auto few = form(pt::resolve(m, c6, q, 6U), pt::Form::grouped);
    check(!few.admissible && few.reason == "fewer layers than groups", "fewer layers than groups: refused by name");
    // A rank that cannot hold its share refuses the form.
    auto tight = cluster(4U, pt::Graph::ring, 30e9);
    const auto big = routed_large();
    const auto t = form(pt::resolve(big, tight, q, 4U), pt::Form::grouped);
    check(!t.admissible && t.reason == "a rank's share of the weights does not fit", "grouped checks every rank's share against its memory");
}

void test_prefill_rules() {
    pt::Query q;
    q.phase = pt::Phase::prefill;
    q.rows = 2048U;
    q.windows = 16U;
    for (const std::uint32_t n : {2U, 3U, 4U}) {
        const auto c = cluster(n, n == 4U ? pt::Graph::ring : pt::Graph::mesh);
        const auto d = pt::resolve(routed_small(), c, q, n);
        check(d.chosen.form != pt::Form::single && d.chosen.ms < form(d, pt::Form::single).ms && covers(d.chosen, 40U), "long prompt: a multi-rank prefill");
        const auto& l = form(d, pt::Form::layers);
        check(l.admissible && l.state == pt::StateOwner::decoder && l.link_ms > 0.0, "layers prefill hands the state to the decoder");
        const double seam = 20496.0 * 2048.0;
        check(l.link_bytes > 0.9 * seam && l.link_bytes < 1.5 * seam * double(l.groups.size() - 1U), "link bytes are per window, not per request");
        pt::Query keep = q;
        keep.decode_keeps_layers = true;
        check(form(pt::resolve(routed_small(), c, keep, n), pt::Form::layers).link_ms < l.link_ms, "layer-owned state: no hand-off");
        if (n > 2U) check(l.groups.size() > 2U, "more ranks: a longer prefill line");
        check(!pt::line(routed_small(), d.chosen).empty(), "receipt line");
    }
    pt::Query shortp = q;
    shortp.rows = 64U;
    shortp.windows = 1U;
    const auto s = pt::resolve(routed_small(), cluster(2U, pt::Graph::mesh), shortp, 2U);
    check(form(s, pt::Form::layers).ms >= form(s, pt::Form::single).ms, "one window has nothing to overlap");
}

void print_table() {
    struct Row { const char* label; pt::Query q; };
    pt::Query c1, c8, verify, pre;
    c1.context_rows = c8.context_rows = verify.context_rows = 8192U;
    c8.ready_requests = 8U;
    verify.rows = 8U;
    pre.phase = pt::Phase::prefill;
    pre.rows = 2048U;
    pre.windows = 16U;
    const Row rows[] = {{"prefill 32K", pre}, {"decode C1", c1}, {"decode C1 verify 8", verify}, {"decode C8", c8}};
    for (const auto& m : {dense(), routed_small(), routed_large()})
        for (const std::uint32_t n : {2U, 3U, 4U})
            for (const auto& r : rows) {
                const auto d = pt::resolve(m, cluster(n, n == 4U ? pt::Graph::ring : pt::Graph::mesh), r.q, n);
                std::printf("%-20s ranks=%u %s\n", r.label, n, pt::line(m, d.chosen).c_str());
            }
}
}  // namespace

int main() {
    try {
        test_even_cuts();
        test_resident_expert_stage();
        test_decode_rules();
        test_measured_gain();
        test_grouped_bounds();
        test_prefill_rules();
        print_table();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        return 1;
    }
    std::printf("pair partition tests: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
