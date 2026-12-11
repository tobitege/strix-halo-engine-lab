// Host test of the shared DFlash row functors (src/spec/dflash_rows.hpp), the bodies the device forward launches:
// the staged top-k equals the host reference's canonical selection (value descending, then the lower id; -0 == +0;
// non-finite logits raise the failure word and never enter), the grouped convolution equals its formula, and the
// selector's edge scores + greedy path follow the chosen predecessor (anchor at step 0, softcap after the correction).

#include "attn_core/dense_flash_keysplit.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/serve/speculative_replay.hpp"
#include "strix/session/step_replay.hpp"
#include "strix/spec/lane/draft_width.hpp"
#include "spec/dflash/context_graph.hpp"
#include "spec/dflash/dflash_rows.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

using namespace strix::spec::dflash::row_ops;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

template <class F>
void run(std::size_t count, F f) {
    for (std::size_t i = 0; i < count; ++i) f(i);
}

std::uint16_t to_bf16(float x) {
    std::uint32_t u = 0;
    const float r = bf16_round(x);
    static_assert(sizeof(u) == sizeof(r));
    std::memcpy(&u, &r, sizeof(u));
    return static_cast<std::uint16_t>(u >> 16U);
}

// The staged top-k of rows x vocab logits as the device runs it: 1024 interleaved chunks -> 64 -> 4 -> 1 lists.
void staged_top_k(const std::vector<float>& logits, unsigned rows, unsigned vocab, unsigned k, std::vector<float>& values,
                  std::vector<std::uint32_t>& ids, unsigned& failure) {
    std::vector<float> a(std::size_t{rows} * kTopChunks * k), b(a.size());
    std::vector<std::uint32_t> ai(a.size()), bi(a.size());
    failure = 0U;
    run(std::size_t{rows} * kTopChunks, TopChunks{logits.data(), vocab, k, a.data(), ai.data(), &failure});
    const auto chunk_values = a;
    const auto chunk_ids = ai;
    run(std::size_t{rows} * 64U, MergeTop{a.data(), ai.data(), kTopChunks, 16U, k, b.data(), bi.data()});
    run(std::size_t{rows} * 4U, MergeTop{b.data(), bi.data(), 64U, 16U, k, a.data(), ai.data()});
    values.assign(std::size_t{rows} * k, 0.0F);
    ids.assign(values.size(), 0U);
    run(rows, MergeTop{a.data(), ai.data(), 4U, 4U, k, values.data(), ids.data()});

    std::vector<float> fused_values(values.size());
    std::vector<std::uint32_t> fused_ids(ids.size());
    const TopMergeTail tail{b.data(), bi.data(), k, fused_values.data(), fused_ids.data()};
    for (unsigned row = 0U; row < rows; ++row) {
        std::array<float, TopMergeTail::local_lists * kMaxTopK> local_values;
        std::array<std::uint32_t, TopMergeTail::local_lists * kMaxTopK> local_ids;
        for (unsigned part = 0U; part < TopMergeTail::local_lists; ++part)
            tail.intermediate(row, part, local_values.data(), local_ids.data());
        tail.finish(row, local_values.data(), local_ids.data());
    }
    expect(fused_ids == ids && std::memcmp(fused_values.data(), values.data(), values.size() * sizeof(float)) == 0,
           "fused top-k tail preserves every staged id and value bit");

    std::vector<float> one_values(values.size());
    std::vector<std::uint32_t> one_ids(ids.size());
    const TopMergeRows merge{chunk_values.data(), chunk_ids.data(), k, one_values.data(), one_ids.data()};
    for (unsigned row = 0U; row < rows; ++row) {
        std::vector<float> level1(std::size_t{TopMergeRows::threads} * kMaxTopK);
        std::vector<std::uint32_t> level1_ids(level1.size());
        std::array<float, TopMergeTail::local_lists * kMaxTopK> level2;
        std::array<std::uint32_t, TopMergeTail::local_lists * kMaxTopK> level2_ids;
        for (unsigned part = 0U; part < TopMergeRows::threads; ++part)
            merge.first(row, part, level1.data(), level1_ids.data());
        for (unsigned part = 0U; part < TopMergeTail::local_lists; ++part)
            merge.second(part, level1.data(), level1_ids.data(), level2.data(), level2_ids.data());
        merge.finish(row, level2.data(), level2_ids.data());
    }
    expect(one_ids == ids && std::memcmp(one_values.data(), values.data(), values.size() * sizeof(float)) == 0,
           "one-pass top-k merge preserves every staged id and value bit");
}

void test_block_row_window() {
    using strix::attn_core::mask::block_row_range;
    using strix::attn_core::mask::block_tile_range;
    constexpr unsigned rows = 8U;
    for (const unsigned anchor : {0U, 3U, 1023U, 1024U, 2047U, 2048U, 2049U, 4096U, 131072U}) {
        for (const unsigned window : {0U, 1U, 4U, 1024U, 2048U}) {
            const auto tiles = block_tile_range(anchor, rows, window, true);
            const auto fixed = block_tile_range(anchor, rows, window, false);
            const unsigned row_zero_begin = window != 0U && anchor >= window ? anchor - window + 1U : 0U;
            const unsigned fixed_begin = window != 0U && anchor > window ? anchor - window : 0U;
            expect(tiles.begin == row_zero_begin && tiles.end == anchor + rows, "tiles cover exactly the first row");
            expect(fixed.begin == fixed_begin && fixed.end == anchor + rows, "fixed tiles retain the checkpoint window");
            for (unsigned row = 0; row < rows; ++row) {
                const auto range = block_row_range(anchor, rows, row, window);
                expect(range.begin >= tiles.begin && range.end == tiles.end, "tile pruning keeps every row's live keys");
                for (unsigned key = 0; key <= anchor + rows; ++key) {
                    // Independent membership check for the DFlash host forward.
                    const bool context = key < anchor && (window == 0U || anchor + row - key < window);
                    const bool block = key >= anchor && key < anchor + rows;
                    expect(range.contains(key) == (context || block), "sliding context and full bidirectional block");
                }
            }
        }
    }
    constexpr unsigned window = 2048U;
    constexpr unsigned anchor = 2U * (window + rows - 1U) - 4U;
    constexpr auto tiles = block_tile_range(anchor, rows, window, true);
    constexpr auto legacy = block_tile_range(anchor, rows, window, false);
    constexpr auto slots = window + rows - 1U;
    static_assert(tiles.end - tiles.begin == slots);
    static_assert(legacy.end - legacy.begin == slots + 1U);
    static_assert(tiles.begin % slots > (tiles.end - 1U) % slots); // the tight ring wraps
    std::vector<unsigned> ring(slots);
    for (unsigned key = tiles.begin; key < tiles.end; ++key) ring[key % slots] = key;
    for (unsigned row = 0; row < rows; ++row) {
        const auto live = block_row_range(anchor, rows, row, window);
        for (unsigned key = live.begin; key < live.end; ++key)
            expect(ring[key % slots] == key, "the first-row tile range sizes a wrapping ring without aliasing");
    }
}

struct SplitMath {
    static float exp2(float x) { return std::exp2(x); }
    static float fma(float a, float b, float c) { return std::fma(a, b, c); }
};

void test_block_key_splits() {
    namespace dense = strix::attn_core::dense;
    namespace mask = strix::attn_core::mask;
    constexpr unsigned rows = 8U, window = 2048U;
    for (const bool row_window : {false, true}) {
        for (const unsigned anchor : {0U, 127U, 2048U, 2173U, 128000U}) {
            const auto plan = dense::block_key_split_plan(anchor, rows, window, row_window);
            const auto whole = row_window ? mask::block_row_range(anchor, rows, 0U, window)
                                          : mask::block_range(anchor, rows, window);
            expect(plan.first == whole.begin && plan.last + 1U == whole.end,
                   "block splits cover just the visible union");
            expect(plan.splits >= 1U && plan.splits <= dense::block_key_split_capacity(rows, window),
                   "live splits fit the replay grid");
            expect(anchor < window || (plan.keys <= window + rows && plan.splits > 1U),
                   "split work stays bounded at long context");
            unsigned cursor = whole.begin;
            for (unsigned split = 0; split < plan.splits; ++split) {
                expect(plan.chunk_begin(split) == cursor && plan.chunk_end(split) > cursor,
                       "split intervals have no gaps or overlap");
                if (split != 0U) expect(cursor % 32U == 0U, "interior cuts keep whole hardware tiles");
                cursor = plan.chunk_end(split);
            }
            expect(cursor == whole.end, "last split ends with the query block");
            for (unsigned row = 0; row < rows; ++row) {
                const auto visible = row_window ? mask::block_row_range(anchor, rows, row, window) : whole;
                for (const bool constant_scores : {true, false}) {
                    constexpr unsigned pitch = 3U;
                    std::vector<float> records(std::size_t{plan.splits} * pitch);
                    const auto score = [constant_scores](unsigned key) {
                        return constant_scores ? 0.0F : static_cast<float>(key % 19U) * 0.125F;
                    };
                    const auto value = [](unsigned key) { return static_cast<float>(key % 31U) * 0.25F; };
                    double ref_num = 0.0, ref_den = 0.0;
                    for (unsigned key = visible.begin; key < visible.end; ++key) {
                        const double weight = std::exp2(double(score(key)));
                        ref_den += weight;
                        ref_num += weight * double(value(key));
                    }
                    unsigned seen = 0U;
                    for (unsigned split = 0; split < plan.splits; ++split) {
                        const unsigned begin = std::max(visible.begin, plan.chunk_begin(split));
                        const unsigned end = std::min(visible.end, plan.chunk_end(split));
                        auto* record = records.data() + std::size_t{split} * pitch;
                        record[0] = mask::excluded_score;
                        for (auto key = begin; key < end; ++key) record[0] = std::max(record[0], score(key));
                        for (auto key = begin; key < end; ++key) {
                            const float weight = std::exp2(score(key) - record[0]);
                            record[1] += weight;
                            record[2] = std::fma(weight, value(key), record[2]);
                            ++seen;
                        }
                    }
                    expect(seen == visible.end - visible.begin, "split masks keep exactly the row's keys");
                    const auto merged = dense::merge_block_split_component<SplitMath>({records.data(), pitch, plan.splits}, 0U);
                    const auto single = static_cast<float>(ref_num / ref_den);
                    expect(constant_scores ? std::bit_cast<std::uint32_t>(merged) == std::bit_cast<std::uint32_t>(single)
                                           : std::abs(merged - single) <= 4.0e-6F,
                           "ascending merge matches single-pass attention");
                }
            }
        }
    }
    expect(dense::block_key_split_plan(0U, 0U, window, true).splits == 0U &&
           dense::block_key_split_plan(128000U, rows, 0U, true).splits == 0U,
           "block split requires a bounded, nonempty query");
}

void test_draft_graph_metadata() {
    namespace exec = strix::exec;
    constexpr unsigned block = 8U, pitch = 2U, ring_slots = 13U, steps = 7U, candidates = 2U;
    constexpr exec::DraftGraphShape captured{steps, block, 15U};
    using strix::session::StepReplayAction;
    strix::session::StepReplayPolicy capture;
    expect(capture.select_bound(captured.proposals) == StepReplayAction::capture, "first use records one graph");
    capture.captured(captured.proposals);
    std::array<std::uint16_t, 64> tap_storage{};
    for (unsigned i = 0; i < tap_storage.size(); ++i) tap_storage[i] = to_bf16(static_cast<float>(i));
    expect(exec::draft_eager_context_end(7U, 42U, 16U, block) == 39U &&
           exec::draft_eager_context_end(7U, 32U, 16U, block) == 32U,
           "only the existing short eager tail can move into the graph");

    std::array<std::uint16_t, 32> codebook{};
    for (unsigned i = 0; i < codebook.size(); ++i) codebook[i] = to_bf16(static_cast<float>(i % 4U) - 1.0F);
    std::array<std::uint32_t, steps * candidates> ids{};
    std::array<float, steps * candidates> unary{};
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = 1U + i;
    const std::array<float, steps> hidden{1.0F, 2.0F, -1.0F, -2.0F, 2.0F, 0.5F, 1.0F};
    for (const unsigned delta : {0U, 1U, 3U, 7U, block}) {
        exec::DraftGraphInput input{tap_storage.data() + (delta % 2U) * pitch, 11U, delta, 11U + delta, delta};
        const exec::DraftGraphShape current{steps, block, 15U};
        expect(captured == current && capture.select_bound(current.proposals) == StepReplayAction::replay,
               "tap pointer, delta and frontier reuse the captured program");
        expect(!(captured == exec::DraftGraphShape{steps - 1U, block, 15U}), "proposal shape changes capture identity");

        std::array<float, block * pitch> wide{};
        unsigned failure = 1U;
        run(wide.size(), WidenGraphTaps{&input, wide.data(), pitch, &failure});
        expect(failure == 1U, "captured widening preserves an eager context failure");
        input.clear_failure = true;
        run(wide.size(), WidenGraphTaps{&input, wide.data(), pitch, &failure});
        expect(failure == 0U, "warm captured widening clears the draft failure");
        std::array<std::uint16_t, ring_slots * pitch> ring_k{}, ring_v{};
        run(wide.size(), StoreIndirectKv{wide.data(), wide.data(), ring_k.data(), ring_v.data(),
            &input.tap_begin, &input.tap_rows, pitch, ring_slots, &failure});
        std::array<std::uint16_t, ring_slots * pitch> eager_ring{};
        for (unsigned row = 0; row < delta; ++row) {
            const auto source = (input.tap_begin + row) * pitch;
            const auto dest = ((input.tap_begin + row) % ring_slots) * pitch;
            std::copy_n(input.taps + source, pitch, eager_ring.data() + dest);
        }
        expect(failure == 0U && ring_k == eager_ring && ring_v == eager_ring,
               "metadata gather and predicated stores match eager writes across wrap");

        std::array<float, steps * candidates * candidates> scores{}, eager_scores{};
        const EdgeScores edge{unary.data(), ids.data(), hidden.data(), codebook.data(), codebook.data(), 0U,
                              static_cast<unsigned>(codebook.size()), candidates, 1U, 30.0F, false, scores.data(), &failure};
        run(scores.size(), AtResidentAnchor{edge, &input});
        auto eager_edge = edge;
        eager_edge.anchor = input.anchor;
        eager_edge.scores = eager_scores.data();
        run(eager_scores.size(), eager_edge);
        std::array<std::uint32_t, steps> picks{}, eager_picks{};
        std::array<float, steps> confidence{}, eager_confidence{};
        run(1U, GreedyPath{scores.data(), ids.data(), steps, candidates, picks.data(), confidence.data()});
        run(1U, GreedyPath{eager_scores.data(), ids.data(), steps, candidates, eager_picks.data(), eager_confidence.data()});
        expect(picks == eager_picks && confidence == eager_confidence, "metadata replay keeps eager drafter IDs and confidence");
    }
}

void test_row_weight_graph_geometry() {
    using namespace strix::spec::dflash;
    constexpr unsigned begin = 5U, block = 8U, depth = 3U, target = 11U, weights = 17U, epoch = 21U;
    for (const unsigned chunk : {block, 16U, 256U}) {
        for (unsigned delta = 0U; delta <= 3U * chunk; ++delta) {
            const auto end = begin + delta;
            const auto plan = context_graph_tail(begin, end, chunk, block, true, true);
            const auto tap_rows = end - plan.eager_end;
            const auto key = solo_context_graph_key(depth, tap_rows, block, target, weights, epoch);
            std::vector<unsigned> eager;
            for (unsigned first = begin; first < end; first += std::min(chunk, end - first))
                eager.push_back(std::min(chunk, end - first));
            std::vector<unsigned> captured;
            for (unsigned first = begin; first < plan.eager_end; first += std::min(chunk, plan.eager_end - first))
                captured.push_back(std::min(chunk, plan.eager_end - first));
            if (key.shape.context_rows != 0U) captured.push_back(key.shape.context_rows);
            expect(captured == eager && tap_rows <= block, "row-weight capture preserves the eager projection widths");
            expect(plan.clear_in_graph == (delta != 0U && tap_rows == delta), "exact graph clears failure exactly once");
        }
    }

    constexpr auto graph = solo_context_graph_key(depth, 1U, block, target, weights, epoch);
    static_assert(graph != solo_context_graph_key(depth, 3U, block, target, weights, epoch));
    static_assert(graph != solo_context_graph_key(depth + 1U, 1U, block, target, weights, epoch));
    static_assert(graph != solo_context_graph_key(depth, 1U, block, target + 1U, weights, epoch));
    static_assert(graph != solo_context_graph_key(depth, 1U, block, target, weights + 1U, epoch));
    static_assert(graph != solo_context_graph_key(depth, 1U, block, target, weights, epoch + 1U));
    static_assert(solo_context_graph_key(depth, 0U, block, target, 0U, epoch) ==
                  solo_context_graph_key(depth, 3U, block, target, 0U, epoch + 1U));
    static_assert(context_graph_tail(begin, begin, 16U, block, false, true).clear_in_graph);
    static_assert(!context_graph_tail(begin, begin + 3U, 16U, block, true, false).clear_in_graph);

    static_assert(is_context_kv(LayerLinear::k) && is_context_kv(LayerLinear::v));
    static_assert(!is_context_kv(LayerLinear::q) && !is_context_kv(LayerLinear::o));
    static_assert(context_kv_weight_bytes(5U, 1024U, 2304U) == 47'185'920U);
    static_assert(context_graph_identity(17U, false) == 17U);
    static_assert(context_graph_identity(17U, true) != context_graph_identity(17U, false));
    static_assert(is_context_projection("fc.weight"));
    for (unsigned layer : {0U, 10U}) {
        expect(is_context_projection(layer_linear_name(layer, LayerLinear::k)) &&
               is_context_projection(layer_linear_name(layer, LayerLinear::v)),
               "joint graph screens out packed context KV");
        expect(!is_context_projection(layer_linear_name(layer, LayerLinear::q)) &&
               !is_context_projection(layer_linear_name(layer, LayerLinear::down)),
               "joint graph admits packed draft-only projections");
    }
}

// The one-pass HIP top-k (TopOnePass) as its kernel runs it: 256 register lists, LDS halving merge.
template <unsigned K>
void onepass_top_k(const std::vector<float>& logits, unsigned rows, unsigned vocab, std::vector<float>& values,
                   std::vector<std::uint32_t>& ids, unsigned& failure) {
    constexpr unsigned T = TopOnePass::threads;
    failure = 0U;
    values.assign(std::size_t{rows} * K, 0.0F);
    ids.assign(values.size(), 0U);
    const TopOnePass pass{logits.data(), vocab, values.data(), ids.data(), &failure};
    std::vector<RegTopList<K>> lists(T);
    std::vector<float> lds_values(T * K);
    std::vector<std::uint32_t> lds_ids(T * K);
    for (unsigned row = 0U; row < rows; ++row) {
        for (unsigned t = 0U; t < T; ++t) pass.scan(row, t, lists[t]);
        for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
            for (unsigned t = s; t < 2U * s; ++t) TopOnePass::store(lists[t], &lds_values[t * K], &lds_ids[t * K]);
            for (unsigned t = 0U; t < s; ++t) TopOnePass::absorb(lists[t], &lds_values[(t + s) * K], &lds_ids[(t + s) * K]);
        }
        TopOnePass::store(lists[0], &values[std::size_t{row} * K], &ids[std::size_t{row} * K]);
    }
}

template <unsigned K>
void check_onepass_equals_staged(const std::vector<float>& logits, unsigned rows, unsigned vocab) {
    std::vector<float> sv, ov;
    std::vector<std::uint32_t> si, oi;
    unsigned sf = 0U, of = 0U;
    staged_top_k(logits, rows, vocab, K, sv, si, sf);
    onepass_top_k<K>(logits, rows, vocab, ov, oi, of);
    expect(si == oi && sv.size() == ov.size() && std::memcmp(sv.data(), ov.data(), sv.size() * sizeof(float)) == 0,
           "one-pass top-k equals the staged ids and value bits");
    expect(sf == of, "one-pass top-k raises the same failure word");
}

template <unsigned... I>
void test_onepass_top_k(std::integer_sequence<unsigned, I...>) {
    for (const unsigned vocab : {1U, 7U, 255U, 1023U, 5003U, 70001U}) {
        const unsigned rows = 3U;
        std::mt19937 rng(11U + vocab);
        std::uniform_int_distribution<int> level(-12, 12);  // heavy ties
        std::vector<float> logits(std::size_t{rows} * vocab);
        for (auto& x : logits) x = static_cast<float>(level(rng)) * 0.5F;
        logits[0] = -0.0F;
        if (vocab > 3U) logits[std::size_t{rows - 1U} * vocab + 3U] = std::numeric_limits<float>::quiet_NaN();
        if (vocab > 9U) logits[vocab + 9U] = std::numeric_limits<float>::infinity();
        (check_onepass_equals_staged<I + 1U>(logits, rows, vocab), ...);
        for (auto& x : logits) x = std::isfinite(x) ? x : 0.0F;  // all finite: failure stays clear on both
        (check_onepass_equals_staged<I + 1U>(logits, rows, vocab), ...);
    }
}

void test_top_merge_admission() {
    using strix::spec::ChainDraftWidthScope;
    const auto admitted = [](unsigned rows) {
        return TopMergeTail::admits(ChainDraftWidthScope::live_lanes(), rows);
    };
    expect(!admitted(1U), "unknown cohort width uses the staged merge");
    {
        const ChainDraftWidthScope singleton(1U);
        constexpr unsigned capacity = strix::exec::kResidentDraftVerifyRows;
        expect(admitted(1U) && admitted(capacity) && !admitted(0U) && !admitted(capacity + 1U),
               "only supported proposal counts fuse at C1");
        for (const unsigned width : {2U, 8U, 32U, 64U}) {
            const ChainDraftWidthScope wide(width);
            expect(!admitted(1U), "a wide cohort with a short per-lane proposal uses the staged merge");
        }
        expect(admitted(1U), "nested scope restores the singleton width");
    }
    expect(!admitted(1U), "leaving a cohort step clears the width");
}

void test_top_k() {
    for (const unsigned k : {16U, 4U, 1U}) {
        const unsigned rows = 3U, vocab = 5003U;  // not a multiple of the chunk count
        std::mt19937 rng(7U + k);
        std::uniform_int_distribution<int> level(-40, 40);  // many ties
        std::vector<float> logits(std::size_t{rows} * vocab);
        for (auto& x : logits) x = static_cast<float>(level(rng)) * 0.25F;
        logits[17] = -0.0F;
        logits[vocab + 5] = 1e9F;  // a clear winner
        logits[2 * vocab + 4000] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> values;
        std::vector<std::uint32_t> ids;
        unsigned failure = 0;
        staged_top_k(logits, rows, vocab, k, values, ids, failure);
        expect(failure == 1U, "a NaN logit raises the failure word");
        for (unsigned r = 0; r < rows; ++r) {
            const float* row = logits.data() + std::size_t{r} * vocab;
            std::vector<std::uint32_t> order(vocab);
            std::iota(order.begin(), order.end(), 0U);
            // The host reference's rule (src/spec/dflash_drafter.cpp), non-finite entries excluded.
            order.erase(std::remove_if(order.begin(), order.end(), [&](std::uint32_t i) { return !std::isfinite(row[i]); }),
                        order.end());
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [row](std::uint32_t l, std::uint32_t rr) {
                return row[l] > row[rr] || (row[l] == row[rr] && l < rr);
            });
            for (unsigned j = 0; j < k; ++j) {
                expect(ids[std::size_t{r} * k + j] == order[j], "staged top-k ids equal the canonical selection");
                expect(values[std::size_t{r} * k + j] == row[order[j]], "staged top-k values equal the logits");
            }
        }
    }
    // All finite: no failure.
    std::vector<float> logits(2000, 0.0F);
    logits[1] = -0.0F;
    std::vector<float> values;
    std::vector<std::uint32_t> ids;
    unsigned failure = 7U;
    staged_top_k(logits, 1U, 2000U, 16U, values, ids, failure);
    expect(failure == 0U, "finite logits leave the failure word clear");
    for (unsigned j = 0; j < 16U; ++j) {
        expect(ids[j] == j, "all-equal logits select the lowest ids in order");
        expect(std::bit_cast<std::uint32_t>(values[j]) == std::bit_cast<std::uint32_t>(logits[j]),
               "staged selection preserves raw logit bits, including signed zero");
    }
}

void test_radix_order() {
    constexpr unsigned k = 16U;
    std::vector<float> score(2011);
    std::vector<std::uint64_t> keys(score.size());
    for (unsigned pattern = 0; pattern < 4U; ++pattern) {
        TopList<k> reference;
        reference.clear();
        for (unsigned i = 0; i < score.size(); ++i) {
            switch (pattern) {
            case 0: score[i] = i % 2U == 0U ? 0.0F : -0.0F; break;
            case 1: score[i] = std::nextafter(1.0F, i % 17U == 0U ? 2.0F : 0.0F); break;
            case 2: score[i] = -static_cast<float>(i % 20U) * 0.042F; break;
            default: score[i] = i < 7U ? static_cast<float>(i) : std::numeric_limits<float>::infinity(); break;
            }
            if (std::isfinite(score[i])) reference.offer(score[i], i, k);
            keys[i] = rank_key(score[i], i);
        }
        if (pattern == 0U) {
            // Pins the incumbent key layout: ordered FP32 bits high, complemented 32-bit ID low.
            expect(rank_key(1.0F, 5U) == ((std::uint64_t{0xbf800000U} << 32U) | std::uint64_t{0xfffffffaU}) &&
                       rank_key(-1.0F, 0U) == ((std::uint64_t{0x407fffffU} << 32U) | std::uint64_t{0xffffffffU}),
                   "radix key layout is the incumbent one");
        }
        std::partial_sort(keys.begin(), keys.begin() + k, keys.end(), std::greater<>{});
        for (unsigned i = 0; i < k; ++i) {
            const float value = rank_value(keys[i], score.data());
            expect(reference.id[i] == rank_id(keys[i]), "radix key preserves exact order and lower-ID ties");
            expect(std::memcmp(&value, &reference.value[i], sizeof(value)) == 0, "radix key preserves FP32 or canonical padding");
        }
    }
}

void test_conv() {
    const unsigned rows = 8U, width = 64U, taps = 2U, group = 16U, groups = width / group;
    std::mt19937 rng(11U);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<float> in(std::size_t{rows} * width), delta(std::size_t{rows} * 2U * taps * groups), out(in.size());
    std::vector<std::uint16_t> base(std::size_t{2U} * taps * width);
    for (auto& x : in) x = u(rng);
    for (auto& x : delta) x = u(rng);
    for (auto& x : base) x = to_bf16(u(rng));
    std::vector<float> rounded(in.size());
    for (unsigned side = 0; side < 2U; ++side) {
        run(in.size(), GroupedDeltaConvolution{in.data(), base.data(), delta.data(), out.data(), width, taps, group, side});
        run(in.size(), GroupedDeltaConvolution<std::uint16_t, true>{in.data(), base.data(), delta.data(), rounded.data(),
                                                       width, taps, group, side});
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < width; ++c) {
                float acc = 0.0F;
                for (unsigned t = 0; t < taps && t <= r; ++t)
                    acc = acc + (decode_bf16(base[(std::size_t{side} * taps + t) * width + c]) +
                                 delta[std::size_t{r} * 2U * taps * groups + (side * taps + t) * groups + c / group]) *
                                    in[std::size_t{r - t} * width + c];
                const auto i = std::size_t{r} * width + c;
                expect(std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(acc),
                       "grouped convolution matches the FP32 reference bits");
                expect(std::bit_cast<std::uint32_t>(rounded[i]) == std::bit_cast<std::uint32_t>(bf16_round(acc)),
                       "resident boundary rounds the reference value to BF16");
            }
        // Row 0 reads only itself (no row before the anchor row).
        expect(out[0] == (decode_bf16(base[std::size_t{side} * taps * width]) +
                          delta[side * taps * groups]) * in[0], "row 0 sees tap 0 only");
    }
}

void test_batched_conv() {
    constexpr unsigned blocks = 3U, rows = 4U, width = 12U, taps = 3U, group = 4U;
    constexpr unsigned delta_width = 2U * taps * width / group;
    constexpr std::size_t stride = rows * width;
    std::array<float, blocks * stride> input{}, expected{}, result{};
    std::array<float, blocks * rows * delta_width> delta{};
    std::array<std::uint16_t, 2U * taps * width> base{};
    std::mt19937 rng(26U);
    std::uniform_real_distribution<float> sample(-4.0F, 4.0F);
    for (auto& value : input) value = sample(rng);
    for (auto& value : delta) value = sample(rng);
    for (auto& value : base) value = to_bf16(sample(rng));

    for (unsigned side = 0U; side < 2U; ++side) {
        for (unsigned block = 0U; block < blocks; ++block)
            run(stride, GroupedDeltaConvolution<std::uint16_t, true>{input.data() + block * stride,
                base.data(), delta.data() + block * rows * delta_width, expected.data() + block * stride,
                width, taps, group, side});
        run(result.size(), GroupedDeltaConvolutionBlocks{{input.data(), base.data(), delta.data(), result.data(),
            width, taps, group, side}, rows, delta_width});
        expect(std::memcmp(result.data(), expected.data(), sizeof(result)) == 0,
               "batched convolution preserves bits and restarts its tap history in each block");
    }
}

void test_widen_round_taps() {
    constexpr unsigned rows = 4U, width = 3U;
    std::array<std::uint16_t, 8U * width> tap_data{};
    for (std::size_t i = 0; i < tap_data.size(); ++i) tap_data[i] = to_bf16(static_cast<float>(i) - 13.0F);
    using strix::spec::RoundDraftNext;
    const std::array<RoundDraftNext, 3U> next{{
        {{tap_data.data(), 3U, 4U, 7U, 5U}, {}},
        {{nullptr, 700U, 0U, 700U, 9U}, {}},
        {{tap_data.data(), 2U, 1U, 3U, 6U}, {}},
    }};
    constexpr std::size_t stride = rows * width;
    std::array<float, next.size() * stride> result{};
    result.fill(-17.0F);
    run(result.size(), WidenRoundTaps{next.data(), result.data(), rows, width});
    for (std::size_t lane = 0; lane < next.size(); ++lane) {
        const auto& context = next[lane].context;
        for (std::size_t i = 0; i < stride; ++i) {
            const auto expected = i / width < context.tap_rows
                ? decode_bf16(tap_data[context.tap_begin * width + i]) : 0.0F;
            expect(std::bit_cast<std::uint32_t>(result[lane * stride + i]) == std::bit_cast<std::uint32_t>(expected),
                   "batched tap widening uses each lane's live rows and zeros the pad");
        }
    }
}

void test_selector() {
    const unsigned steps = 7U, K = 16U, rank = 32U, vocab = 300U;
    const std::uint32_t anchor = 123U;
    std::mt19937 rng(5U);
    std::uniform_real_distribution<float> u(-2.0F, 2.0F);
    std::uniform_int_distribution<std::uint32_t> id(0U, vocab - 1U);
    std::vector<float> unary(std::size_t{steps} * K), hidden(std::size_t{steps} * rank);
    std::vector<std::uint32_t> cand(unary.size());
    std::vector<std::uint16_t> pred(std::size_t{vocab} * rank), succ(pred.size());
    for (auto& x : unary) x = u(rng) * 20.0F;
    for (auto& x : hidden) x = u(rng);
    for (auto& x : cand) x = id(rng);
    for (auto& x : pred) x = to_bf16(u(rng));
    for (auto& x : succ) x = to_bf16(u(rng));
    unsigned failure = 0U;
    for (const bool before : {false, true}) {
        const float cap = 30.0F;
        std::vector<float> scores(std::size_t{steps} * K * K);
        run(scores.size(), EdgeScores{unary.data(), cand.data(), hidden.data(), pred.data(), succ.data(), anchor, vocab, K,
                                      rank, cap, before, scores.data(), &failure});
        std::vector<std::uint32_t> picks(steps);
        run(1U, GreedyPath{scores.data(), cand.data(), steps, K, picks.data()});
        // The optional confidence output leaves the picks unchanged and holds each pick's softmax over its K options.
        std::vector<std::uint32_t> picks_c(steps);
        std::vector<float> confidence(steps, -1.0F);
        run(1U, GreedyPath{scores.data(), cand.data(), steps, K, picks_c.data(), confidence.data()});
        expect(picks_c == picks, "confidence output keeps the greedy path");
        // Independent replay of the reference path.
        std::uint32_t prev_index = 0U;
        for (unsigned j = 0; j < steps; ++j) {
            const std::uint32_t prev = j == 0U ? anchor : cand[std::size_t{j - 1U} * K + prev_index];
            unsigned best = 0U;
            float best_score = -std::numeric_limits<float>::infinity();
            for (unsigned c = 0; c < K; ++c) {
                float p[8]{};
                for (unsigned q = 0; q < rank; ++q) {
                    const float weighted = decode_bf16(pred[std::size_t{prev} * rank + q]) *
                                           hidden[std::size_t{j} * rank + q];
                    p[q % 8U] += weighted * decode_bf16(succ[std::size_t{cand[std::size_t{j} * K + c]} * rank + q]);
                }
                const float dot = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                float s = unary[std::size_t{j} * K + c];
                if (before) s = cap * std::tanh(s / cap);
                float e = s + dot;
                if (!before) e = cap * std::tanh(e / cap);
                const auto i = (std::size_t{j} * K + prev_index) * K + c;
                expect(std::bit_cast<std::uint32_t>(scores[i]) == std::bit_cast<std::uint32_t>(e),
                       "edge score matches the reference reduction bits");
                if (c == 0U || e > best_score) {
                    best = c;
                    best_score = e;
                }
            }
            expect(picks[j] == cand[std::size_t{j} * K + best], "greedy path follows the chosen predecessor");
            {
                const float* row = scores.data() + (std::size_t{j} * K + (j == 0U ? 0U : prev_index)) * K;
                double sum = 0.0;
                for (unsigned c = 0; c < K; ++c) sum += std::exp(double(row[c]) - double(best_score));
                expect(std::fabs(double(confidence[j]) - 1.0 / sum) < 1e-5, "pick confidence = softmax over K options");
            }
            prev_index = best;
        }
        // Step 0 has one predecessor (the anchor): the other rows are never read and score -inf.
        expect(std::isinf(scores[K]) && scores[K] < 0.0F, "step 0 rows past the anchor are excluded");
    }
    // Anchor ids beyond the codebooks clamp to the last row (as the host reference).
    std::vector<float> scores(std::size_t{1U} * K * K), clamped(scores.size());
    run(scores.size(), EdgeScores{unary.data(), cand.data(), hidden.data(), pred.data(), succ.data(), vocab + 50U, vocab, K,
                                  rank, 30.0F, false, scores.data(), &failure});
    run(clamped.size(), EdgeScores{unary.data(), cand.data(), hidden.data(), pred.data(), succ.data(), vocab - 1U, vocab, K,
                                   rank, 30.0F, false, clamped.data(), &failure});
    expect(scores == clamped && failure == 0U, "anchor beyond the codebooks reads the last row");
    cand[0] = std::numeric_limits<std::uint32_t>::max();
    EdgeScores{unary.data(), cand.data(), hidden.data(), pred.data(), succ.data(), anchor, vocab, K,
               rank, 30.0F, false, scores.data(), &failure}(0U);
    expect(failure != 0U && scores[0] == -std::numeric_limits<float>::infinity(),
           "a vacant top-k entry is rejected before indexing a codebook");
}

void test_batched_proposals() {
    constexpr unsigned lanes = 64U, depth = 7U, block = depth + 1U;
    constexpr unsigned K = 4U, width = 8U, rank = 8U, vocab = 251U;
    constexpr unsigned heads = lanes * depth;
    std::vector<LaneInput> input(lanes);
    std::vector<std::uint16_t> embedding(vocab * width), codebook(vocab * rank);
    std::vector<float> unary(heads * K), hidden(heads * rank);
    std::vector<std::uint32_t> candidates(heads * K);
    for (unsigned i = 0; i < embedding.size(); ++i) embedding[i] = to_bf16(static_cast<float>(i));
    for (unsigned i = 0; i < codebook.size(); ++i) codebook[i] = to_bf16(static_cast<float>(i % 31U) / 32.0F);
    for (unsigned i = 0; i < unary.size(); ++i) {
        unary[i] = static_cast<float>(i % 7U) / 4.0F;
        candidates[i] = i % vocab;
    }
    for (unsigned i = 0; i < hidden.size(); ++i) hidden[i] = static_cast<float>(i % 9U) / 8.0F;
    for (unsigned i = 0; i < lanes; ++i) {
        input[i] = {i * 3U, i * 769U + 1U, i % depth + 1U, i % 3U == 0U ? 0.0 : 0.6,
                    strix::speculation_rng_detail::identity_key({17U + i, 1U, 2U}), i % 5U == 0U};
    }

    std::vector<float> packed(lanes * block * width), baseline(packed.size()), head(heads * width);
    run(packed.size(), EmbedBlocks{{embedding.data(), 0U, vocab - 1U, width, packed.data()}, input.data(), block});
    for (unsigned i = 0; i < lanes; ++i)
        run(block * width, EmbedBlock{embedding.data(), input[i].anchor, vocab - 1U, width,
                                     baseline.data() + i * block * width});
    expect(packed == baseline, "batch embedding is identical to individual blocks");
    // Two disjoint launch ranges cover the packed prefix. The second range
    // starts in the middle of the work image, with larger source positions.
    std::fill(packed.begin(), packed.end(), -1.0F);
    const TapBlock first_taps{{{embedding.data(), nullptr, nullptr, 0U, 3U},
                          {embedding.data() + 6U * width, nullptr, nullptr, 2U, 29U}}, 2U, 5U};
    const TapBlock second_taps{{{embedding.data() + 20U * width, nullptr, nullptr, 5U, 1031U}}, 1U, 1U};
    run(first_taps.rows * width, WidenTapBlock{first_taps, width, packed.data()});
    run(second_taps.rows * width, WidenTapBlock{second_taps, width, packed.data()});
    const std::array<unsigned, 6U> source_rows{0U, 1U, 6U, 7U, 8U, 20U};
    for (unsigned row = 0U; row < source_rows.size(); ++row)
        for (unsigned col = 0U; col < width; ++col)
            expect(packed[row * width + col] == decode_bf16(embedding[source_rows[row] * width + col]),
                   "tap packing respects ragged source ranges and destination offsets");
    expect(packed[source_rows.size() * width] == -1.0F, "tap packing leaves the tail untouched");
    std::iota(packed.begin(), packed.end(), 0.0F);
    run(head.size(), PackHeadRows{packed.data(), head.data(), block, depth, width});
    for (unsigned i = 0; i < lanes; ++i)
        expect(std::equal(head.data() + i * depth * width, head.data() + (i + 1U) * depth * width,
                          packed.data() + (i * block + 1U) * width), "head rows skip each block anchor");

    unsigned failure = 0U;
    std::vector<float> scores(heads * K * K), scores_ref(scores.size());
    run(scores.size(), BatchEdgeScores{{unary.data(), candidates.data(), hidden.data(), codebook.data(),
        codebook.data(), 0U, vocab, K, rank, 20.0F, false, scores.data(), &failure}, input.data(), depth});
    for (unsigned i = 0; i < lanes; ++i) {
        const auto first = i * depth;
        run(depth * K * K, EdgeScores{unary.data() + first * K, candidates.data() + first * K,
            hidden.data() + first * rank, codebook.data(), codebook.data(), input[i].anchor, vocab, K, rank,
            20.0F, false, scores_ref.data() + first * K * K, &failure});
    }
    expect(failure == 0U && scores == scores_ref, "batch edge scores retain anchor, predecessor and arithmetic");

    std::array<std::uint32_t, heads> greedy{}, picked{};
    std::array<float, heads> greedy_claim{}, claims{};
    const BatchPaths<false> ordered{scores.data(), candidates.data(), input.data(), depth, K, vocab,
                                   greedy.data(), greedy_claim.data(), &failure};
    run(lanes, ordered);
    const BatchPaths<true> sampled{scores.data(), candidates.data(), input.data(), depth, K, vocab,
                                  picked.data(), claims.data(), &failure};
    for (unsigned i = lanes; i-- > 0U;) sampled(i);
    for (unsigned i = 0; i < lanes; ++i) {
        const auto first = i * depth;
        std::array<std::uint32_t, depth> ids{};
        std::array<float, depth> expected_claim{};
        const auto* edges = scores.data() + first * K * K;
        const auto* cols = candidates.data() + first * K;
        GreedyPath{edges, cols, depth, K, ids.data(), expected_claim.data()}(0U);
        expect(std::equal(ids.begin(), ids.end(), greedy.data() + first) &&
               std::equal(expected_claim.begin(), expected_claim.end(), greedy_claim.data() + first),
               "greedy batch preserves proposal IDs and confidence bytes");
        const auto& lane = input[i];
        if (lane.temperature == 0.0) {
            expect(std::equal(ids.begin(), ids.end(), picked.data() + first), "sampled batch preserves greedy neighbors");
            continue;
        }
        strix::exec::ResidentDraftVerifyInput resident{};
        resident.lease.generation = 1U;
        resident.frontier = lane.position;
        resident.rng_key = lane.rng_key;
        resident.context = lane.position + block;
        resident.remaining = block;
        strix::ResidentTokenDraftBatch sample{};
        std::array<std::uint32_t, depth * K> support{};
        std::array<double, depth * K> probability{};
        SamplePath{edges, cols, lane.count, K, vocab, lane.temperature, true, lane.argmax, &resident, ids.data(),
                   support.data(), probability.data(), &sample, &failure}(0U);
        expect(failure == 0U && sample.count == lane.count &&
               std::equal(ids.begin(), ids.begin() + lane.count, picked.data() + first),
               "batch draw matches the resident sampler at the same seed and position");
        for (unsigned row = 0U; row < lane.count; ++row) {
            const auto draft = sample.rows[row];
            const auto* end = draft.distribution.tokens + K;
            const auto* found = std::find(draft.distribution.tokens, end, draft.token);
            expect(found != end && claims[first + row] == static_cast<float>(draft.distribution.probabilities[found - draft.distribution.tokens]),
                   "sampled draft publishes the probability of its chosen token");
        }
        for (unsigned row = lane.count; row < depth; ++row)
            expect(picked[first + row] == 0U && claims[first + row] == 0.0F, "sampled lane leaves a zero-padded tail");
    }

    input[1].temperature = std::numeric_limits<double>::quiet_NaN();
    sampled(1U);
    expect(failure != 0U, "invalid draft sampling parameters flag the reply");
}

void test_selectorless_batch_scores() {
    constexpr unsigned lanes = 2U, depth = 2U, vocab = 17U;
    const std::array<LaneInput, lanes> inputs{{{0U, 5U, depth, 0.6}, {1U, 9U, depth, 0.0}}};
    const std::array<std::uint32_t, lanes * depth> ids{3U, 7U, 11U, 13U};
    const std::array<float, lanes * depth> unary{-2.0F, 4.0F, 5.0F, -3.0F};
    auto edges = unary;
    edges.fill(std::numeric_limits<float>::quiet_NaN());
    std::array<std::uint32_t, lanes * depth> picked{}, scalar{};
    std::array<float, lanes * depth> confidence{}, scalar_confidence{};
    unsigned failure = 0U;

    run(lanes, BatchPaths<true>{path_score_storage(0U, true, unary.data(), edges.data()), ids.data(),
        inputs.data(), depth, 1U, vocab, picked.data(), confidence.data(), &failure});
    for (unsigned lane = 0U; lane < lanes; ++lane) {
        const auto first = lane * depth;
        GreedyPath{unary.data() + first, ids.data() + first, depth, 1U,
                   scalar.data() + first, scalar_confidence.data() + first}(0U);
    }
    expect(picked == scalar && picked == ids && failure == 0U, "selectorless sampled batch preserves IDs");
    expect(confidence == scalar_confidence && std::ranges::all_of(confidence, [](float p) { return p == 1.0F; }),
           "selectorless sampled batch reads valid unary confidence with poisoned edge storage");
    expect(path_score_storage(0U, false, unary.data(), edges.data()) == edges.data() &&
           path_score_storage(8U, true, unary.data(), edges.data()) == edges.data(),
           "selector scores or a completed unary copy use edge storage");
}

// A fixed-width pass pads with lanes that borrow the first live lane's slot
// at position 0. Their block store must leave that lane's ring untouched,
// even when the live lane's own block maps to the same ring slots.
void test_padded_lanes_keep_live_ring() {
    using strix::spec::RoundDraftNext;
    constexpr unsigned block = 8U, width = 4U, slots = 24U;
    const auto digest = [](const std::array<std::uint16_t, slots * width>& ring) {
        std::uint64_t h = 1469598103934665603ULL;
        for (const auto v : ring) h = (h ^ v) * 1099511628211ULL;
        return h;
    };
    for (const unsigned frontier : {3U, 30U}) {
        RoundDraftNext live{};
        live.context.anchor = 7U;
        live.context.frontier = frontier;
        live.frontier.ready = true;
        live.frontier.depth = 7U;
        live.slot = 2U;
        RoundDraftNext pad{};
        pad.slot = live.slot;
        const std::array inputs{round_lane_input(live, true, true), round_lane_input(pad, true, false),
                                round_lane_input(live, false, true)};
        expect(inputs[0].count == 7U && inputs[0].store_rows >= block, "live lane drafts and stores its block");
        expect(inputs[1].count == 0U && inputs[1].store_rows == 0U && inputs[1].slot == live.slot,
               "padded lane borrows the slot but neither drafts nor stores");
        expect(inputs[2].count == 7U && inputs[2].store_rows == ~0U, "an unpadded pass stores every lane");

        std::array<float, 2U * block * width> rows{};
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(i < block * width ? 1 + i : 1000 + i);
        std::array<std::uint16_t, slots * width> ring_k{}, ring_v{};
        unsigned failure = 0U;
        const auto store = [&](unsigned lane, const unsigned* live_rows) {
            const auto position = inputs[lane].position;
            run(block * width, StoreIndirectKv{rows.data() + lane * block * width, rows.data() + lane * block * width,
                ring_k.data(), ring_v.data(), &position, live_rows, width, slots, &failure});
        };
        store(0U, &inputs[0].store_rows);
        const auto live_digest = digest(ring_k);
        store(1U, &inputs[1].store_rows);
        expect(failure == 0U && digest(ring_k) == live_digest && digest(ring_v) == live_digest,
               "padded store leaves the live lane's ring digest unchanged");
        store(1U, nullptr);
        expect(digest(ring_k) != live_digest, "an unmasked padded store would overwrite the live ring");
    }
}

void test_replay_reads_current_lane_metadata() {
    using namespace strix::attn::lanes;
    using namespace strix::serve;

    std::array<std::uint16_t, 6U> keys{7U, 17U, 27U, 37U, 47U, 57U};
    std::array<PreparedBf16Lane, 6U> rings{};
    for (std::size_t i = 0U; i < rings.size(); ++i) rings[i].keys = &keys[i];

    struct Row {
        unsigned position;
        unsigned slot;
    };
    std::array<Row, 2U> input{{{31U, 0U}, {99U, 1U}}};
    std::array<unsigned, 2U> output{};
    const auto* base = reinterpret_cast<const unsigned char*>(input.data());
    // Each slot has two layers. Replay always consumes layer 1 of the
    // currently named slot, including reorders and a new ring binding.
    const DeviceLaneCaches device_rings{rings.data() + 1U, base + offsetof(Row, slot), sizeof(Row), 2U};
    const DeviceLanePositions positions{base, sizeof(Row), offsetof(Row, position)};
    struct FakeBackend {
        std::function<void()> launch;
    };
    SpeculativeReplayCache<StagedDraftReplayKey, FakeBackend, 2U> cache;
    unsigned recorded = 0U;
    const auto replay = [&](const StagedDraftReplayKey& key) {
        return cache.submit(key, [&](auto& backend) {
            if (!backend.launch) {
                ++recorded;
                backend.launch = [&, device_rings, positions] {
                    for (std::size_t lane = 0U; lane < output.size(); ++lane)
                        output[lane] = *device_rings.resolve(lane).keys + positions.resolve(lane, 0U);
                };
            }
            backend.launch();
            return true;
        });
    };
    StagedDraftReplayKey key{2U, 3U, 0U};
    expect(replay(key) == SpeculativeReplayResult::capture && output == std::array{48U, 136U},
           "first physical draft shape captures");
    input = {{{101U, 1U}, {63U, 0U}}};
    expect(replay(key) == SpeculativeReplayResult::replay && output == std::array{138U, 80U},
           "same shape replays after changing position and lane order");
    input = {{{104U, 2U}, {69U, 0U}}};
    expect(replay(key) == SpeculativeReplayResult::replay && output == std::array{161U, 86U},
           "same shape replays when a different slot joins");
    input = {{{511U, 0U}, {673U, 1U}}};
    rings[1].keys = &keys[0];
    expect(replay(key) == SpeculativeReplayResult::replay && output == std::array{518U, 710U},
           "replay reads a new cache binding at a reused slot");
    ++key.native_projection.dense;
    expect(replay(key) == SpeculativeReplayResult::capture && recorded == 2U,
           "changed physical projection captures separately");
    ++key.depth;
    expect(replay(key) == SpeculativeReplayResult::capacity && recorded == 2U,
           "cold shapes leave the bounded cache intact");
    --key.depth;
    expect(replay(key) == SpeculativeReplayResult::replay && recorded == 2U,
           "known shape still replays after a capacity miss");
    cache.reset(1U);
    expect(cache.submit(key, [](auto&) { return false; }) == SpeculativeReplayResult::capture_failed,
           "capture failure lets the caller fall back eagerly");
    expect(cache.submit(key, [](auto&) { return false; }) == SpeculativeReplayResult::capture_failed &&
               replay(key) == SpeculativeReplayResult::unavailable && recorded == 2U,
           "a key that failed twice (one retry) does not attempt another capture");
    cache.reset(2U);
    expect(replay(key) == SpeculativeReplayResult::capture && recorded == 3U,
           "launch-format epoch change retires the captured executable");

    constexpr auto shape = indirect_draft_shape(33U, std::array{3U, 1U});
    static_assert(is_indirect_draft_shape(shape));
    static_assert(shape != indirect_draft_shape(33U, std::array{1U, 3U}));
    static_assert(shape != indirect_draft_shape(32U, std::array{3U, 1U}));
    static_assert(indirect_draft_shape(33U, std::array{3U, 0U}) == 0U);
    static_assert(indirect_draft_shape(16U, std::array{1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U}) == 0U);
    strix::spec::RoundDraftSeed seed{};
    seed.slot = 3U;
    expect(strix::spec::advance_round_draft(seed, 0U, 0U, false, 1U).slot == 3U,
           "continuation publishes the slot even when the frontier cannot advance");
}

// Draft replay pads live lanes to a rung of the verify-row ladder; the cache
// bounded to the (rung, depth) ladder never answers key-capacity.
void test_replay_lane_ladder() {
    using namespace strix::serve;
    static_assert(replay_lane_rung(0U, 32U) == 0U && replay_lane_rung(33U, 32U) == 0U);
    static_assert(replay_lane_rung(1U, 32U) == 1U && replay_lane_rung(3U, 32U) == 4U);
    static_assert(replay_lane_rung(17U, 32U) == 32U && replay_lane_rung(33U, 64U) == 48U);
    static_assert(replay_lane_rung(17U, 20U) == 20U && replay_lane_rung(20U, 20U) == 20U,
                  "a non-ladder capacity is the top rung");
    static_assert(replay_lane_rungs(32U) == 6U && replay_lane_rungs(20U) == 6U && replay_lane_rungs(64U) == 8U);
    static_assert(replay_draft_ladder(32U, 7U) == 42U);
    for (const unsigned capacity : {1U, 5U, 20U, 32U, 64U, 100U}) {
        unsigned last = 0U;
        for (unsigned live = 1U; live <= capacity; ++live) {
            const auto rung = replay_lane_rung(live, capacity);
            expect(rung >= live && rung <= capacity && rung >= last, "rung covers the live lanes, monotone, capped");
            last = rung;
        }
    }

    struct Fake {
        bool installed = false;
    };
    constexpr unsigned capacity = 20U, depths = 7U;
    SpeculativeReplayCache<StagedDraftReplayKey, Fake, kSpeculativeReplayLadderCeiling> cache;
    cache.bound(replay_draft_ladder(capacity, depths));
    cache.reset(1U);
    unsigned recorded = 0U;
    const auto submit = [&](unsigned live, unsigned depth) {
        const StagedDraftReplayKey key{replay_lane_rung(live, capacity), depth, 2U};
        return cache.submit(key, [&](Fake& graph) {
            recorded += graph.installed ? 0U : 1U;
            graph.installed = true;
            return true;
        });
    };
    // Two sweeps in opposite live order: every live count and depth.
    for (unsigned sweep = 0U; sweep < 2U; ++sweep)
        for (unsigned i = 0U; i < capacity; ++i)
            for (unsigned depth = 1U; depth <= depths; ++depth) {
                const auto live = sweep == 0U ? i + 1U : capacity - i;
                const auto result = submit(live, depth);
                expect(result != SpeculativeReplayResult::capacity, "a ladder key never misses on capacity");
            }
    const auto& counts = cache.counts();
    expect(recorded == replay_draft_ladder(capacity, depths) && counts.capture == recorded,
           "one capture per (rung, depth)");
    expect(counts.replay == 2U * capacity * depths - recorded && counts.capacity == 0U, "everything else replays");
    expect(cache.limit() == replay_draft_ladder(capacity, depths) && cache.size() == cache.limit(),
           "the runtime limit is the ladder");
    expect(cache.contains({replay_lane_rung(17U, capacity), 3U, 2U}) && !cache.contains({16U, 3U, 9U}),
           "contains names captured keys only");
    expect(cache.receipt_due() == (counts.submissions() % kSpeculativeReplayReceiptPeriod == 0U),
           "receipt cadence follows the submission count");
    cache.count_lanes(17U, 20U);
    expect(cache.counts().live_lanes == 17U && cache.counts().padded_lanes == 20U, "lane receipt counts");
    cache.bound(1U);
    expect(cache.size() == 0U && submit(1U, 1U) == SpeculativeReplayResult::capture &&
           submit(2U, 1U) == SpeculativeReplayResult::capacity, "an unbounded key stream still stops at the limit");

    // A failed capture is retried once, then the key stays eager; a binding
    // mismatch is counted (and a submission) without touching the cache.
    SpeculativeReplayCache<StagedDraftReplayKey, Fake, kSpeculativeReplayLadderCeiling> retry;
    retry.bound(8U);
    unsigned attempts = 0U;
    const StagedDraftReplayKey failing{4U, 2U, 2U};
    const auto fail_first = [&](Fake& graph) {
        graph.installed = ++attempts >= 2U;
        return graph.installed;
    };
    expect(retry.submit(failing, fail_first) == SpeculativeReplayResult::capture_failed &&
           retry.submit(failing, fail_first) == SpeculativeReplayResult::capture &&
           retry.submit(failing, fail_first) == SpeculativeReplayResult::replay && attempts == 3U,
           "one retry installs a capture that failed once");
    const StagedDraftReplayKey broken{8U, 2U, 2U};
    const auto never = [&](Fake&) { ++attempts; return false; };
    attempts = 0U;
    expect(retry.submit(broken, never) == SpeculativeReplayResult::capture_failed &&
           retry.submit(broken, never) == SpeculativeReplayResult::capture_failed &&
           retry.submit(broken, never) == SpeculativeReplayResult::unavailable && attempts == 2U,
           "a key that fails twice stays eager without a third capture");
    const auto same_rung = [](const StagedDraftReplayKey& a, const StagedDraftReplayKey& b) { return a.blocks == b.blocks; };
    expect(retry.submit_bound({4U, 5U, 2U}, same_rung, fail_first) == SpeculativeReplayResult::binding_mismatch,
           "another binding of a captured rung runs eagerly");
    const auto& rc = retry.counts();
    expect(rc.failed == 3U && rc.capture == 1U && rc.replay == 1U && rc.unavailable == 1U && rc.mismatch == 1U &&
           rc.submissions() == 7U, "every result is counted once, mismatches included");
}

}  // namespace

int main() {
    test_block_row_window();
    test_block_key_splits();
    test_draft_graph_metadata();
    test_row_weight_graph_geometry();
    test_top_merge_admission();
    test_top_k();
    test_onepass_top_k(std::make_integer_sequence<unsigned, kMaxTopK>{});
    test_radix_order();
    test_conv();
    test_batched_conv();
    test_widen_round_taps();
    test_selector();
    test_batched_proposals();
    test_selectorless_batch_scores();
    test_replay_reads_current_lane_metadata();
    test_padded_lanes_keep_live_ring();
    test_replay_lane_ladder();
    if (failures) {
        std::fprintf(stderr, "spec_dflash_rows_tests: %d failures\n", failures);
        return 1;
    }
    std::printf("spec_dflash_rows_tests: PASS\n");
    return 0;
}
