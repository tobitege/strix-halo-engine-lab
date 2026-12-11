// attn::RowSplitWork: the compact row-split grid runs exactly the CTAs of the row
// grid that do work (row, rows, shard), each once, for any CTA count, and the
// per-thread chunked scan of the CUDA kernel gives the sequential enumeration.
#include "strix/attn/decode_plan.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

namespace {

using strix::attn::DecodeRowSplit;
using strix::attn::RowSplitWork;

struct Row {
    bool writes = true;
    unsigned slot = 0U;
    unsigned position = 0U;
};

struct Lanes {
    std::vector<Row> rows;
    bool writes(unsigned row) const { return rows[row].writes; }
    unsigned position(unsigned row) const { return rows[row].position; }
    // state::lane_continues_window
    bool continues(unsigned row) const {
        return row != 0U && writes(row) && writes(row - 1U) && rows[row].slot == rows[row - 1U].slot &&
            rows[row].position == rows[row - 1U].position + 1U;
    }
};

// (row, rows, shard, clear) of one working CTA.
using Item = std::tuple<unsigned, unsigned, unsigned, bool>;

// The CTAs of flash_row_split_decode_tiles (kv head fixed) that do work.
std::vector<Item> row_grid(const Lanes& lanes, unsigned first, unsigned width, unsigned window, unsigned bound,
                           bool pack) {
    std::vector<Item> out;
    for (unsigned y = 0U; y < width; ++y)
        for (unsigned z = 0U; z < bound; ++z) {
            const unsigned row = first + y;
            if (!lanes.writes(row)) {
                if (z == 0U) out.emplace_back(y, 0U, 0U, true);
                continue;
            }
            const auto plan = DecodeRowSplit::at(lanes.position(row), window);
            if (z >= plan.splits) continue;
            // RowSplitContinuation
            const auto continues = [&](unsigned local) {
                const unsigned next = first + local;
                return lanes.continues(next) &&
                    plan.shares_key_scan(DecodeRowSplit::at(lanes.position(next), window)) &&
                    plan.shares_key_scan(DecodeRowSplit::at(lanes.position(next - 1U), window));
            };
            const unsigned rows = strix::attn::row_split_tile_rows(y, width, pack, continues);
            if (rows == 0U) continue;
            out.emplace_back(y, rows, z, false);
        }
    return out;
}

// The words of flash_row_split_decode_work (step 1).
std::vector<unsigned> words_of(const Lanes& lanes, unsigned first, unsigned width, unsigned window, unsigned bound) {
    std::vector<unsigned> words(width);
    for (unsigned y = 0U; y < width; ++y) {
        const unsigned row = first + y;
        const bool writes = lanes.writes(row);
        unsigned splits = 0U;
        bool joins = false;
        if (writes) {
            const auto plan = DecodeRowSplit::at(lanes.position(row), window);
            splits = plan.splits;
            joins = y != 0U && lanes.continues(row) &&
                plan.shares_key_scan(DecodeRowSplit::at(lanes.position(row - 1U), window));
        }
        words[y] = RowSplitWork::word(writes, joins, splits, bound);
    }
    return words;
}

// Steps 2-3 of the kernel, thread by thread: chunk marks and sums, exclusive
// max / sum over the earlier chunks (the warp and CTA scans), then the prefix.
std::vector<unsigned> chunked_prefix(const std::vector<unsigned>& words, unsigned width, bool pack,
                                     unsigned threads) {
    const unsigned per = RowSplitWork::chunk_rows(width, threads);
    std::vector<unsigned> mark(threads, 0U), sums(threads, 0U), prefix(width, 0U);
    for (unsigned t = 0U; t < threads; ++t) {
        const unsigned lo = std::min(t * per, width), hi = std::min(lo + per, width);
        for (unsigned y = lo; y < hi; ++y)
            if (!RowSplitWork::continues(words[y])) mark[t] = y + 1U;
    }
    for (unsigned t = 0U; t < threads; ++t) {
        const unsigned lo = std::min(t * per, width), hi = std::min(lo + per, width);
        unsigned exclusive = 0U;
        for (unsigned u = 0U; u < t; ++u) exclusive = std::max(exclusive, mark[u]);
        unsigned start = exclusive == 0U ? 0U : exclusive - 1U, sum = 0U;
        for (unsigned y = lo; y < hi; ++y) {
            if (!RowSplitWork::continues(words[y])) start = y;
            sum += RowSplitWork::items(words[y], y - start, pack);
            prefix[y] = sum;
        }
        sums[t] = sum;
    }
    for (unsigned t = 0U; t < threads; ++t) {
        const unsigned lo = std::min(t * per, width), hi = std::min(lo + per, width);
        unsigned before = 0U;
        for (unsigned u = 0U; u < t; ++u) before += sums[u];
        for (unsigned y = lo; y < hi; ++y) prefix[y] += before;
    }
    return prefix;
}

// Step 4 for a grid of `ctas` per KV head: every item exactly once.
std::vector<Item> compact_grid(const std::vector<unsigned>& words, const std::vector<unsigned>& prefix,
                               unsigned width, bool pack, unsigned ctas) {
    std::vector<Item> out;
    const unsigned items = width == 0U ? 0U : prefix[width - 1U];
    std::vector<unsigned> seen(items, 0U);
    for (unsigned cta = 0U; cta < ctas; ++cta)
        for (unsigned k = cta; k < items; k += ctas) {
            ++seen[k];
            const unsigned y = RowSplitWork::find(prefix, width, k);
            assert(prefix[y] > k && (y == 0U || prefix[y - 1U] <= k));
            const unsigned shard = k - (y == 0U ? 0U : prefix[y - 1U]);
            if (!RowSplitWork::writes(words[y])) {
                assert(shard == 0U);
                out.emplace_back(y, 0U, 0U, true);
                continue;
            }
            out.emplace_back(y, RowSplitWork::tile_rows(words, y, width, pack), shard, false);
        }
    for (const auto n : seen) assert(n == 1U);
    return out;
}

// Lane columns as a cohort step lays them out: windows of 1..8 rows of one slot,
// holes, adjacent windows of different slots, positions near 64-key blocks and
// the capacity bands (512 / 1024 / 2048).
Lanes random_lanes(std::mt19937& rng, unsigned count) {
    static constexpr unsigned anchors[] = {5U, 60U, 125U, 500U, 509U, 1015U, 1020U, 2040U, 2045U, 4090U, 9000U};
    std::uniform_int_distribution<unsigned> len(1U, 8U), pick(0U, 10U), jitter(0U, 9U), coin(0U, 9U);
    Lanes lanes;
    unsigned slot = 0U;
    while (lanes.rows.size() < count) {
        const unsigned rows = len(rng);
        const bool hole = coin(rng) == 0U;
        const unsigned base = anchors[pick(rng)] + jitter(rng);
        // Sometimes the next window keeps the slot (a continuation that must break on position).
        if (coin(rng) != 0U) ++slot;
        for (unsigned r = 0U; r < rows && lanes.rows.size() < count; ++r)
            lanes.rows.push_back({!hole, slot, base + r});
    }
    return lanes;
}

void check(const Lanes& lanes, unsigned first, unsigned width, unsigned window, unsigned bound, bool pack) {
    auto incumbent = row_grid(lanes, first, width, window, bound, pack);
    const auto words = words_of(lanes, first, width, window, bound);
    std::vector<Item> sequential;
    const unsigned items = RowSplitWork::describe(words, width, pack, [&](unsigned, unsigned y, unsigned j) {
        const bool clear = !RowSplitWork::writes(words[y]);
        sequential.emplace_back(y, clear ? 0U : RowSplitWork::tile_rows(words, y, width, pack), j, clear);
    });
    assert(items == incumbent.size());
    std::sort(incumbent.begin(), incumbent.end());
    auto ordered = sequential;
    std::sort(ordered.begin(), ordered.end());
    assert(ordered == incumbent);
    // Inclusive prefix of the sequential order (items are emitted in row order).
    std::vector<unsigned> expected(width, 0U);
    for (const auto& item : sequential) ++expected[std::get<0>(item)];
    for (unsigned y = 1U; y < width; ++y) expected[y] += expected[y - 1U];
    for (unsigned k = 1U; k < sequential.size(); ++k) assert(std::get<0>(sequential[k - 1U]) <= std::get<0>(sequential[k]));
    for (const unsigned threads : {1U, 7U, 32U, 128U}) {
        const auto prefix = chunked_prefix(words, width, pack, threads);
        assert(prefix == expected);
        for (const unsigned ctas : {1U, 3U, 47U, 71U, width * bound + 5U}) {
            auto got = compact_grid(words, prefix, width, pack, ctas);
            std::sort(got.begin(), got.end());
            assert(got == incumbent);
        }
    }
}

void fixed_cases() {
    // C64 x 8 rows, short context: 64 tiles x 1 shard of 512 x 16 row-grid CTAs.
    Lanes lanes;
    for (unsigned s = 0U; s < 64U; ++s)
        for (unsigned r = 0U; r < 8U; ++r) lanes.rows.push_back({true, s, 300U + 3U * s + r});
    const auto words = words_of(lanes, 0U, 512U, 0U, 16U);
    unsigned items = RowSplitWork::describe(words, 512U, true, [](unsigned, unsigned, unsigned) {});
    // Windows 300+3s .. +7 cross a 64-key block for some s and pack as 2 tiles there.
    unsigned crossing = 0U;
    for (unsigned s = 0U; s < 64U; ++s)
        crossing += (300U + 3U * s) / 64U != (307U + 3U * s) / 64U ? 1U : 0U;
    assert(items == 64U + crossing);
    assert(row_grid(lanes, 0U, 512U, 0U, 16U, true).size() == items);
    std::printf("c64x8 short: row grid %u CTAs/kv head, working %u (%u windows split at a 64-key block)\n",
                512U * 16U, items, crossing);
    // Long context: every tile owns its 16 shards.
    for (auto& row : lanes.rows) row.position += 4000U;
    const auto long_words = words_of(lanes, 0U, 512U, 0U, 16U);
    items = RowSplitWork::describe(long_words, 512U, true, [](unsigned, unsigned, unsigned) {});
    assert(items % 16U == 0U && items >= 64U * 16U);
    // The grid is a device constant.
    assert(RowSplitWork::grid(512U, 16U, 2U, 188U, 8U) == 47U);
    assert(RowSplitWork::grid(1U, 1U, 2U, 188U, 8U) == 1U);
    assert(RowSplitWork::grid(8U, 16U, 3U, 188U, 8U) == 71U);
    // A row capped by a smaller bound keeps only shards below it.
    assert(RowSplitWork::shards(RowSplitWork::word(true, false, 16U, 8U)) == 8U);
    assert(RowSplitWork::items(RowSplitWork::word(false, true, 16U, 8U), 3U, true) == 1U);
}

}  // namespace

int main() {
    fixed_cases();
    std::mt19937 rng(20261204U);
    std::uniform_int_distribution<unsigned> widths(1U, 1024U), bounds(1U, 16U), coin(0U, 1U);
    for (unsigned trial = 0U; trial < 300U; ++trial) {
        const unsigned count = widths(rng);
        const auto lanes = random_lanes(rng, count + 9U);
        const unsigned first = trial % 3U == 0U ? std::uniform_int_distribution<unsigned>(0U, 9U)(rng) : 0U;
        const unsigned window = coin(rng) != 0U ? 1024U : 0U;
        const unsigned bound = trial % 2U == 0U ? (window != 0U ? 8U : 16U) : bounds(rng);
        check(lanes, first, count, window, bound, coin(rng) != 0U);
    }
    std::printf("row_split_work: 300 random slices + fixed cases PASS\n");
    return 0;
}
