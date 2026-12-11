// Row liveness rule (include/strix/prefill_row_liveness.hpp): which prompt rows each layer must run.
#include "strix/prefill_row_liveness.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

namespace lv = strix::prefill_liveness;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << '\n'; ++failures; }
}

// Gemma 4 E4B producer map (src/gemma4/model/gguf.cpp): layers 0..23 own K/V, 24..41 read layers 22 / 23.
constexpr unsigned e4b_layers = 42;
constexpr bool e4b_owns(unsigned l) { return l < 24; }
constexpr std::array<std::uint32_t, 5> dflash_taps{5, 11, 17, 23, 35};

void draft_prompt_chunks() {
    using lv::HiddenDemand;
    const auto flash_plan = [](HiddenDemand demand, std::size_t remaining, bool defer) {
        const auto hidden = lv::prompt_chunk_hidden_demand(demand, remaining, defer);
        const bool last = hidden == HiddenDemand::last_committed;
        return lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = hidden == HiddenDemand::all_rows,
                                              .head_row = last, .tail_row_invariant = false, .head_row_tolerant = last});
    };
    const auto intermediate = flash_plan(HiddenDemand::last_committed, 1536, true);
    expect(intermediate.full_layers == 24 && intermediate.cache_only_last && intermediate.ends_at_state(),
           "single-device E4B WMMA/flash MTP chunk ends at K/V while prompt rows remain");
    const auto off = flash_plan(HiddenDemand::last_committed, 1536, false);
    expect(off.full_layers == 24 && off.cache_only_last && off.tail, "off keeps the tolerant drafter tail");
    expect(flash_plan(HiddenDemand::last_committed, 1, true).tail, "anchor-only boundary preserves last hidden");
    expect(!flash_plan(HiddenDemand::all_rows, 1536, true).narrows(), "all-row draft consumer preserves the stack");

    // A final chunk (only the anchor remains) inside a call of several prompts: the pass reads a member's last row
    // only through every row (src/gemma4/prefill/target.hip: hidden_last with parts > 1), so the member defers it.
    const auto grouped = [](HiddenDemand demand, std::size_t members, bool defer) {
        const auto hidden = lv::grouped_prompt_chunk_hidden_demand(demand, 1, defer, members);
        return lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = hidden != HiddenDemand::none && members > 1,
                                              .head_row = hidden == HiddenDemand::last_committed,
                                              .tail_row_invariant = false,
                                              .head_row_tolerant = hidden == HiddenDemand::last_committed});
    };
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::last_committed, 1, true, 3) == HiddenDemand::none,
           "grouped final chunk defers the drafter's last-committed row");
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::last_committed, 1, true, 1) ==
               HiddenDemand::last_committed, "a lone final chunk keeps its anchor boundary");
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::last_committed, 1, false, 3) ==
               HiddenDemand::last_committed, "defer off keeps the grouped final row");
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::all_rows, 1, true, 3) == HiddenDemand::all_rows,
           "an all-row consumer is never deferred");
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::last_committed, 1536, true, 1) == HiddenDemand::none,
           "a lone intermediate chunk keeps the incumbent deferral");
    expect(lv::grouped_prompt_chunk_hidden_demand(HiddenDemand::none, 1, true, 3) == HiddenDemand::none,
           "no drafter reads nothing");
    const auto narrowed = grouped(HiddenDemand::last_committed, 3, true);
    expect(narrowed.full_layers == 24 && narrowed.cache_only_last && narrowed.ends_at_state() &&
               lv::skipped_row_layers(narrowed, 885) == 885ULL * 18,
           "grouped members with a deferred row stop at layer 23 caches (18 layers of every row skipped)");
    expect(!grouped(HiddenDemand::last_committed, 3, false).narrows(),
           "the incumbent grouped read member runs the full stack");
}

void gemma_e4b() {
    // Engine chunk, no drafter: nothing reads a row past layer 23's caches, not even the last row.
    {
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(p.cut() && p.full_layers == 24 && p.cache_only_last && !p.tail && p.ends_at_state(), "E4B plain chunk stops at layer 23 caches");
        expect(lv::skipped_row_layers(p, 512) == 512ULL * 18, "E4B plain chunk removes 18 layers of every row");
    }
    // A pass whose last row is read (logits now or deferred): the last row runs layers 24..41 alone.
    {
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = true, .head_row_tolerant = false});
        expect(p.cut() && p.full_layers == 24 && p.cache_only_last && p.tail && !p.ends_at_state(), "E4B read chunk keeps a one-row tail");
        expect(lv::skipped_row_layers(p, 512) == 511ULL * 18, "E4B read chunk removes 18 layers of all rows but the last");
    }
    // The same pass on kernels whose row bytes depend on the call's rows: no cut.
    {
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(!p.narrows() && p.full_layers == e4b_layers, "row-dependent kernels run the full stack");
    }
    // The same kernels when the last row is read only by a drafter (MTP last_committed hidden): the plan of the
    // invariant read chunk (cut at 24, one-row tail); the state writes below the cut are those of the full stack.
    {
        const auto tolerant = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = false, .head_row_tolerant = true});
        const auto exact = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = true, .head_row_tolerant = false});
        expect(tolerant.cut() && tolerant.full_layers == 24 && tolerant.cache_only_last && tolerant.tail && !tolerant.ends_at_state(),
               "E4B drafter-read chunk on row-dependent kernels keeps a one-row tail");
        expect(tolerant.full_layers == exact.full_layers && tolerant.cache_only_last == exact.cache_only_last && tolerant.tail == exact.tail,
               "a tolerant head reader plans as an invariant one");
        expect(lv::skipped_row_layers(tolerant, 1024) == 1023ULL * 18, "E4B drafter-read 1024-row chunk removes 18 layers of 1023 rows");
        // A tolerant reader never widens the plan: every row read stays full, an unread head stays at the caches.
        const auto all = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = true, .head_row = true, .tail_row_invariant = false, .head_row_tolerant = true});
        expect(!all.narrows(), "every row read: full stack whatever the head reader");
        const auto unread = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = true});
        expect(unread.ends_at_state() && unread.full_layers == 24, "no head reader: the chunk still ends at the layer 23 caches");
    }
    // DFlash taps read layer 35 for every row: rows run to layer 35, layers 36..41 are dead; layer 23 stays whole.
    {
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = dflash_taps, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(p.cut() && p.full_layers == 36 && !p.cache_only_last && !p.tail, "DFlash taps keep rows to layer 35");
        expect(lv::skipped_row_layers(p, 512) == 512ULL * 6, "DFlash chunk removes 6 layers");
    }
    // A tap on the last owner's output keeps that layer whole.
    {
        constexpr std::array<std::uint32_t, 4> low{5, 11, 17, 23};
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = low, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(p.cut() && p.full_layers == 24 && !p.cache_only_last, "a tap at layer 23 keeps its output");
    }
    // Final-norm rows of every row (Eagle / MTP drafters, all-row logits, a pipeline seam): no cut.
    {
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = {}, .every_row = true, .head_row = true, .tail_row_invariant = true, .head_row_tolerant = false});
        expect(!p.narrows() && lv::skipped_row_layers(p, 512) == 0, "every-row readers run the full stack");
    }
    // Tap indices past the stack read nothing (a smaller model than the tap table).
    {
        constexpr std::array<std::uint32_t, 1> past{99};
        const auto p = lv::plan(e4b_layers, e4b_owns, {.taps = past, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(p.full_layers == 24, "out-of-stack taps are ignored");
    }
}

// Stacks whose every layer owns state (Qwen hybrids: attention K/V or GDN recurrent state; DS41, GLM, MiniMax): no
// layer sits above the last owner. Only the last layer's post-cache work of unread rows is dead (the headless rule).
void every_layer_owns() {
    constexpr auto all = [](unsigned) { return true; };
    for (const unsigned layers : {40U, 43U, 48U, 62U, 64U}) {
        const auto engine = lv::plan(layers, all, {.taps = {}, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false});
        expect(!engine.cut() && engine.cache_only_last && engine.full_layers == layers && engine.ends_at_state(),
               "all-owner stack: last layer cache-only, nothing above");
        expect(lv::skipped_row_layers(engine, 512) == 0, "all-owner stack removes no layer");
        const auto read = lv::plan(layers, all, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = true, .head_row_tolerant = false});
        expect(!read.cut() && read.cache_only_last && read.tail, "all-owner stack: last row finishes the last layer alone");
    }
}

void edges() {
    constexpr auto none = [](unsigned) { return false; };
    expect(!lv::plan(0, none, {}).narrows(), "empty stack");
    expect(!lv::plan(8, none, {.taps = {}, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false}).narrows(),
           "a stack without state or readers is left alone");
    // A stateful layer only at the bottom.
    const auto p = lv::plan(8, [](unsigned l) { return l == 0; }, {.taps = {}, .every_row = false, .head_row = true, .tail_row_invariant = true, .head_row_tolerant = false});
    expect(p.full_layers == 1 && p.cache_only_last && p.tail && lv::skipped_row_layers(p, 3) == 2ULL * 7, "bottom owner");
    static_assert(lv::plan(42, e4b_owns, {.taps = {}, .every_row = false, .head_row = false, .tail_row_invariant = false, .head_row_tolerant = false}).full_layers == 24);
}

}  // namespace

int main() {
    draft_prompt_chunks();
    gemma_e4b();
    every_layer_owns();
    edges();
    if (failures) return EXIT_FAILURE;
    std::cout << "prefill row liveness: all checks passed\n";
    return EXIT_SUCCESS;
}
