// Host invariants of the decode-lane plan for the prepared BF16 flash (src/attn_core/prepared_bf16_lanes_plan.hpp):
// a lane's split count, workspace region and image rows depend only on the lane itself, never on the cohort width.
#include "attn_core/cohort_decode_tiles.hpp"
#include "attn_core/hip_decode_wmma_plan.hpp"
#include "attn_core/prepared_bf16_lanes_plan.hpp"
#include "strix/attn/kv_page_rows.hpp"
#include "strix/lowprec/contract.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace dense = strix::attn_core::dense;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// The fields prepared_bf16_lane_args reads and writes (PreparedBf16Args is a device header).
struct Bias {
    const float* logits;
    unsigned heads;
    unsigned extent;
};
struct Sinks {
    const float* logits;
    unsigned heads;
};
struct Args {
    const float* queries;
    float* output;
    const std::uint16_t* keys;
    const std::uint16_t* values;
    unsigned rows;
    unsigned first_position;
    unsigned window;
    unsigned cache_slots;
    bool wrapped;
    Bias relative_bias;
    Sinks sinks;
};

constexpr unsigned kHeads = 24U, kDim = 128U, kExtent = 64U;

void splits_follow_the_lane_position() {
    for (const unsigned window : {0U, 1024U}) {
        for (unsigned position = 0; position < 20000U; position += 37U) {
            const unsigned own = dense::lane_key_splits(position, window);
            check(own == dense::small_row_key_splits(position, 1U, window), "lane splits = one-row rule");
            check(own >= 1U && own <= dense::kKeySplitMaxChunks, "lane splits in range");
            // The same lane inside cohorts of any width keeps its own count; the grid depth is the cohort maximum.
            std::vector<dense::PreparedBf16Lane> cohort;
            for (unsigned width = 1; width <= dense::kMaxPreparedBf16Lanes; ++width) {
                cohort.push_back({nullptr, nullptr, width == 1U ? position : (position * width + 911U) % 30000U, 0, 0});
                check(dense::lane_key_splits(cohort.front().first_position, window) == own, "width-independent");
                check(dense::max_lane_key_splits(cohort, window) >= own, "grid covers the lane");
            }
        }
    }
    const std::array<dense::PreparedBf16Lane, 3> lanes{{{nullptr, nullptr, 10U, 0, 0},
                                                        {nullptr, nullptr, 5000U, 0, 0},
                                                        {nullptr, nullptr, 300U, 0, 0}}};
    check(dense::max_lane_key_splits(lanes, 0U) == dense::small_row_key_splits(5000U, 1U, 0U), "grid = max lane");
}

void workspace_regions_are_disjoint_and_complete() {
    const std::size_t per = dense::lane_workspace_floats(kHeads, kDim);
    check(per == std::size_t(dense::kKeySplitMaxChunks) * kHeads * (kDim + 2U), "lane region size");
    // The one-row layout of flash_body / combine_body at any split count stays inside the lane's region.
    for (unsigned splits = 2; splits <= dense::kKeySplitMaxChunks; ++splits) {
        const std::size_t last_acc = ((std::size_t(splits - 1U) * 1U + 0U) * kHeads + (kHeads - 1U)) * kDim + kDim;
        const std::size_t last_stat =
            std::size_t(splits) * kHeads * kDim + ((std::size_t(splits - 1U) * 1U + 0U) * kHeads + kHeads - 1U) * 2U + 2U;
        check(last_acc <= per && last_stat <= per, "one-row layout inside the lane region");
        check(dense::workspace_floats(1U, kHeads, kDim, splits) <= per, "one-lane workspace fits");
    }
    // The resident decoders size the Split-K workspace for min(rows, 16) rows at 16 chunks: that holds as many lanes.
    for (unsigned rows = 1; rows <= 40U; ++rows) {
        const auto ws = dense::key_split_workspace_floats(rows, kHeads, kDim);
        const unsigned expect = rows < dense::kMaxPreparedBf16Lanes ? rows : dense::kMaxPreparedBf16Lanes;
        check(dense::lanes_per_launch(ws, kHeads, kDim) == expect, "lanes per launch from the decoder workspace");
    }
    check(dense::lanes_per_launch(per - 1U, kHeads, kDim) == 0U, "a short workspace holds no lane");
}

// Device-descriptor step lanes on the packed WMMA kernel: a C8 depth-7 round (64 rows) is one launch set per visit
// when the decoder sizes its workspace with step_lane_workspace_floats; the non-WMMA route keeps 16-lane sets.
void step_lanes_cover_the_round_in_one_launch() {
    const std::size_t per = dense::lane_workspace_floats(kHeads, kDim);
    for (unsigned rows = 1; rows <= 600U; rows += rows < 80U ? 1U : 37U) {
        const auto ws = dense::step_lane_workspace_floats(rows, kHeads, kDim);
        check(ws >= dense::key_split_workspace_floats(rows, kHeads, kDim), "step workspace holds the incumbent one");
        const unsigned cap = rows < dense::kStepLaneLaunchRows ? rows : dense::kStepLaneLaunchRows;
        check(ws / per >= cap, "step workspace holds one region per launch row");
        for (unsigned splits : {1U, 2U, 8U, 16U}) {
            const unsigned wmma = dense::step_lanes_per_launch(rows, splits, ws, kHeads, kDim, true);
            check(wmma == (splits <= 1U ? rows : cap), "WMMA step: one launch up to the launch rows");
            check(std::size_t{wmma} * (splits > 1U ? per : 0U) <= ws, "every launched lane owns a region");
            const unsigned flash = dense::step_lanes_per_launch(rows, splits, ws, kHeads, kDim, false);
            const unsigned incumbent = splits > 1U ? dense::lanes_per_launch(ws, kHeads, kDim)
                                                   : dense::kMaxPreparedBf16Lanes;
            check(flash == incumbent, "non-WMMA step keeps the incumbent 16-lane sets");
        }
    }
    // The C8 round: 4 launch sets of 16 rows before, 1 of 64 now; an incumbent-sized workspace still gives 16.
    const auto c8 = dense::step_lane_workspace_floats(64U, kHeads, kDim);
    check(dense::step_lanes_per_launch(64U, 8U, c8, kHeads, kDim, true) == 64U, "C8 round: one launch");
    check(dense::step_lanes_per_launch(64U, 8U, dense::key_split_workspace_floats(64U, kHeads, kDim), kHeads, kDim, true)
              == 16U, "incumbent workspace: 16-lane launches");
    check(dense::step_lanes_per_launch(64U, 8U, per - 1U, kHeads, kDim, true) == 0U, "a short workspace holds no lane");
}

// A wide step launch keeps the incumbent's query tiles: with step_lane_tile_period, every lane of one launch gets the
// tile rows (HipDecodeWmmaTile::count) and the short-row tail test it had as a lane of its own 16-lane set, for windows
// of every depth (1..10 rows, straddling set boundaries or not), so the rows keep their bits.
void wide_step_launch_keeps_the_set_tiles() {
    using Tile = strix::attn_core::HipDecodeWmmaTile<3U>;
    check(dense::step_lane_tile_period(16U) == 0U && dense::step_lane_tile_period(64U) == 16U, "tile period");
    const std::size_t per = dense::lane_workspace_floats(kHeads, kDim);
    check(dense::step_lanes_per_launch(128U, 8U, 40U * per, kHeads, kDim, true) == 32U, "a partial launch ends on a set");
    check(dense::step_lanes_per_launch(40U, 8U, 40U * per, kHeads, kDim, true) == 40U, "a whole round is one launch");
    check(dense::step_row_lanes_per_launch(64U, 8U, 64U * per, kHeads, kDim) == 16U &&
          dense::step_row_lanes_per_launch(64U, 1U, 64U * per, kHeads, kDim) == 64U &&
          dense::step_row_lanes_per_launch(64U, 8U, 8U * per, kHeads, kDim) == 8U, "row mode keeps its incumbent plan");
    check(dense::step_lane_launch_count(49U, 0U, 49U, true) == 48U && dense::step_lane_launch_count(49U, 48U, 49U, true) == 1U,
          "a lone tail lane keeps its own launch");
    check(dense::step_lane_launch_count(49U, 0U, 49U, false) == 49U, "same route: the tail lane joins the launch");
    check(dense::step_lane_launch_count(17U, 0U, 17U, true) == 16U && dense::step_lane_launch_count(16U, 0U, 16U, true) == 16U &&
          dense::step_lane_launch_count(50U, 0U, 50U, true) == 50U, "only a one-lane tail set splits");
    std::uint32_t seed = 12345U;
    for (unsigned trial = 0; trial < 400U; ++trial) {
        std::vector<bool> continues;  // continues[l]: lane l continues the window of lane l - 1
        while (continues.size() < 64U) {
            seed = seed * 1664525U + 1013904223U;
            const unsigned depth = trial < 10U ? trial + 1U : 1U + (seed >> 8U) % 10U;
            for (unsigned r = 0; r < depth && continues.size() < 128U; ++r) continues.push_back(r != 0U);
        }
        const auto count = static_cast<unsigned>(continues.size());
        const unsigned period = dense::step_lane_tile_period(count);
        const auto wide = [&](unsigned l) { return (period == 0U || l % period != 0U) && continues[l]; };
        for (unsigned set = 0; set < count; set += dense::kMaxPreparedBf16Lanes) {
            const unsigned size = count - set < dense::kMaxPreparedBf16Lanes ? count - set : dense::kMaxPreparedBf16Lanes;
            const auto own = [&](unsigned l) { return static_cast<bool>(continues[set + l]); };
            for (unsigned l = 0; l < size; ++l) {
                check(Tile::count(set + l, count, wide) == Tile::count(l, size, own), "wide launch keeps the set tile");
                check((set + l != 0U && wide(set + l)) == (l != 0U && own(l)), "wide launch keeps the short-row tail");
            }
        }
    }
}

void lane_arguments_address_their_own_rows() {
    std::vector<float> queries(4U * kHeads * kDim), output(queries.size());
    std::vector<float> bias(4U * kHeads * kExtent), sinks(4U * kHeads);
    std::array<std::uint16_t, 8> caches{};
    const Args base{queries.data(), output.data(), nullptr, nullptr, 7U, 99U, 1024U, 0U, false,
                    {bias.data(), kHeads, kExtent}, {sinks.data(), kHeads}};
    for (unsigned index = 0; index < 4U; ++index) {
        const dense::PreparedBf16Lane lane{&caches[2U * index], &caches[2U * index + 1U], 100U + index, 4096U, index & 1U};
        const auto a = dense::prepared_bf16_lane_args(base, lane, index, kHeads, kDim);
        check(a.queries == queries.data() + std::size_t(index) * kHeads * kDim, "query row");
        check(a.output == output.data() + std::size_t(index) * kHeads * kDim, "output row");
        check(a.relative_bias.logits == bias.data() + std::size_t(index) * kHeads * kExtent, "relative logits row");
        check(a.sinks.logits == sinks.data() + std::size_t(index) * kHeads, "sink row");
        check(a.keys == lane.keys && a.values == lane.values, "own cache");
        check(a.rows == 1U && a.first_position == lane.first_position && a.cache_slots == 4096U, "one row at own position");
        check(a.wrapped == ((index & 1U) != 0U) && a.window == 1024U, "own wrap, shared window");
    }
    Args no_bias = base;
    no_bias.relative_bias.logits = nullptr;
    no_bias.sinks.logits = nullptr;
    const auto a = dense::prepared_bf16_lane_args(no_bias, {&caches[0], &caches[1], 3U, 8U, 0U}, 2U, kHeads, kDim);
    check(a.relative_bias.logits == nullptr && a.sinks.logits == nullptr, "absent bias and sinks stay absent");
}

void lanes_write_distinct_caches() {
    std::array<std::uint16_t, 6> c{};
    const std::array<dense::PreparedBf16Lane, 2> ok{{{&c[0], &c[1], 1U, 8U, 0U}, {&c[2], &c[3], 1U, 8U, 0U}}};
    check(dense::distinct_lane_caches(ok), "distinct caches admitted");
    const std::array<dense::PreparedBf16Lane, 2> same{{{&c[0], &c[1], 1U, 8U, 0U}, {&c[0], &c[4], 2U, 8U, 0U}}};
    check(!dense::distinct_lane_caches(same), "shared key cache refused");
    const std::array<dense::PreparedBf16Lane, 2> cross{{{&c[0], &c[1], 1U, 8U, 0U}, {&c[2], &c[0], 2U, 8U, 0U}}};
    check(!dense::distinct_lane_caches(cross), "value cache = other key cache refused");
    const std::array<dense::PreparedBf16Lane, 1> null_cache{{{nullptr, &c[1], 1U, 8U, 0U}}};
    check(!dense::distinct_lane_caches(null_cache), "null cache refused");
}

void one_sequence_lanes_share_a_ring_that_holds_them() {
    std::array<std::uint16_t, 6> c{};
    using L = dense::PreparedBf16Lane;
    // A verify window: four consecutive rows of one sequence on a 1024-key window ring of 1024 - 1 + 8 slots.
    const std::array<L, 4> window{{{&c[0], &c[1], 5000U, 1031U, 1U}, {&c[0], &c[1], 5001U, 1031U, 1U},
                                   {&c[0], &c[1], 5002U, 1031U, 1U}, {&c[0], &c[1], 5003U, 1031U, 1U}}};
    check(dense::sequence_lane_caches(window, 1024U), "consecutive rows on a ring that holds window - 1 + rows");
    check(!dense::distinct_lane_caches(window), "the cohort rule still refuses one cache");
    check(dense::sequence_lane_caches(std::span<const L>(window).first(1U), 1024U), "one lane");
    // Ring one slot short of window - 1 + 4: the fourth row's store would reuse a slot the first row reads.
    std::array<L, 4> tight = window;
    for (auto& lane : tight) lane.cache_slots = 1026U;
    check(dense::sequence_lane_caches(std::span<const L>(tight).first(3U), 1024U), "three rows fit 1026 slots");
    check(!dense::sequence_lane_caches(tight, 1024U), "four rows need 1027 slots");
    check(!dense::sequence_lane_caches(window, 0U), "a ring without a window is refused");
    // Linear (full attention) cache: no slot reuse.
    const std::array<L, 2> linear{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[1], 8U, 4096U, 0U}}};
    check(dense::sequence_lane_caches(linear, 0U), "full-attention rows on a linear cache");
    // Order, gaps and mixed geometry are refused.
    const std::array<L, 2> gap{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[1], 9U, 4096U, 0U}}};
    const std::array<L, 2> back{{{&c[0], &c[1], 8U, 4096U, 0U}, {&c[0], &c[1], 7U, 4096U, 0U}}};
    const std::array<L, 2> slots{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[1], 8U, 2048U, 0U}}};
    check(!dense::sequence_lane_caches(gap, 0U) && !dense::sequence_lane_caches(back, 0U), "non-consecutive rows");
    check(!dense::sequence_lane_caches(slots, 0U), "one cache with two geometries");
    // A sequence's rows must be adjacent lanes; other lanes keep distinct, non-aliasing caches.
    const std::array<L, 3> split{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[2], &c[3], 3U, 4096U, 0U},
                                  {&c[0], &c[1], 8U, 4096U, 0U}}};
    check(!dense::sequence_lane_caches(split, 0U), "a sequence split by another lane");
    const std::array<L, 3> two{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[1], 8U, 4096U, 0U},
                                {&c[2], &c[3], 3U, 4096U, 0U}}};
    check(dense::sequence_lane_caches(two, 0U), "a verify run next to another sequence's lane");
    const std::array<L, 3> alias{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[1], 8U, 4096U, 0U},
                                  {&c[2], &c[0], 3U, 4096U, 0U}}};
    check(!dense::sequence_lane_caches(alias, 0U), "a value cache that is the run's key cache");
    const std::array<L, 2> half{{{&c[0], &c[1], 7U, 4096U, 0U}, {&c[0], &c[4], 8U, 4096U, 0U}}};
    check(!dense::sequence_lane_caches(half, 0U), "a shared key cache with another value cache");
}


// A non-associative sequence makes a missing tile, shift in split ownership,
// or reordered traversal observable at the partials.
float tile_value(unsigned tile) {
    constexpr std::array<float, 4> sequence{0x1p24F, 1.0F, -0x1p24F, 2.0F};
    return sequence[tile % sequence.size()];
}

void cohort_loads_each_tile_once() {
    for (const unsigned first : {0U, 14U, 122U, 127U, 1019U, 1023U, 1037U, 2053U, 2493U, 131066U}) {
        for (const unsigned window : {0U, 17U, 1024U}) {
            for (unsigned rows = 1U; rows <= dense::kMaxCohortDecodeRows; ++rows) {
                const auto plan = dense::cohort_decode_tiles(first, rows, window);
                const unsigned begin = strix::attn_core::mask::window_lo(first, window) / 16U;
                const unsigned end = (first + rows - 1U) / 16U + 1U;
                check(plan.bands != 0U && plan.cuts[0] == begin && plan.cuts[plan.bands] == end,
                      "cohort covers the visible union");
                std::vector<unsigned> read_count(end - begin);
                for (unsigned band = 0U; band < plan.bands; ++band)
                    for (unsigned tile = plan.cuts[band]; tile < plan.cuts[band + 1U]; ++tile)
                        ++read_count[tile - begin];
                for (auto n : read_count) check(n == 1U, "one global tile read per lane");

                for (unsigned row = 0U; row < rows; ++row) {
                    const unsigned position = first + row;
                    const auto p = dense::decode_key_partition(position, window);
                    const unsigned lo = strix::attn_core::mask::window_lo(position, window) / 16U;
                    const unsigned hi = position / 16U + 1U;
                    const unsigned splits = dense::lane_key_splits(position, window);
                    const unsigned share = (hi - lo + splits - 1U) / splits;
                    check(p.begin == lo && p.end == hi && p.share == share && p.splits == splits,
                          "same one-row tile partition");
                    for (unsigned split = 0U; split < p.nonempty_splits(); ++split) {
                        const unsigned start = lo + split * share;
                        const unsigned stop = std::min(hi, start + share);
                        float expected = 0.0F;
                        for (unsigned tile = start; tile < stop; ++tile) expected += tile_value(tile);
                        float actual = 0.0F;
                        unsigned owners = 0U;
                        for (unsigned band = 0U; band < plan.bands; ++band) {
                            const unsigned band_begin = std::max(start, plan.cuts[band]);
                            const unsigned band_end = std::min(stop, plan.cuts[band + 1U]);
                            owners += band_begin < band_end;
                            for (unsigned tile = band_begin; tile < band_end; ++tile) actual += tile_value(tile);
                        }
                        check(owners == 1U, "each original split has one owner");
                        check(std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected),
                              "one-row split accumulation order");
                    }
                    check(p.nonempty_splits() <= splits && lo + p.nonempty_splits() * share >= hi,
                          "combine skips only empty trailing splits");
                }
            }
        }
    }
    check(dense::cohort_decode_tiles(1024U, 0U, 0U).bands == 0U &&
          dense::cohort_decode_tiles(1024U, dense::kMaxCohortDecodeRows + 1U, 0U).bands == 0U &&
          dense::cohort_decode_tiles(UINT_MAX, 1U, 0U).bands == 0U,
          "invalid query spans refused");
}

void paged_bf16_matches_contiguous_rows() {
    namespace pages = strix::attn::kv_pages;
    constexpr unsigned heads = 2U, dim = 8U;
    for (const unsigned page_rows : {16U, 64U}) {
        // A trimmed logical page directory whose physical pages are out of order.
        const std::array<std::uint32_t, 3> directory{3U, 0U, 2U};
        strix::lowprec::KvQRowSelection s{};
        s.pages = directory.data();
        s.page_rows = page_rows;
        s.first_page = 17U;
        s.page_count = directory.size();
        s.physical_rows = 4U * page_rows;
        const unsigned rows = 3U * page_rows;
        const unsigned begin = 17U * page_rows;
        for (unsigned plane = 0; plane < 2U; ++plane) {
            std::vector<std::uint16_t> linear(rows * heads * dim), slab(s.physical_rows * heads * dim);
            for (unsigned row = 0; row < rows; ++row) {
                const unsigned physical = directory[row / page_rows] * page_rows + row % page_rows;
                for (unsigned head = 0U; head < heads; ++head)
                    for (unsigned d = 0U; d < dim; ++d) {
                        const auto bits = static_cast<std::uint16_t>(1009U * plane + row * heads * dim + head * dim + d);
                        linear[(row * heads + head) * dim + d] = bits;
                        slab[(head * s.physical_rows + physical) * dim + d] = bits;
                    }
            }
            for (unsigned row = 0; row < rows; ++row)
                for (unsigned head = 0; head < heads; ++head) {
                    const auto offset = pages::bf16_offset(s, begin + row, head, dim);
                    check(offset < slab.size(), "page gather is inside the slab");
                    if (offset >= slab.size()) continue;
                    for (unsigned d = 0; d < dim; ++d)
                        check(slab[offset + d] == linear[(row * heads + head) * dim + d], "page gather bits");
                }
        }
        check(pages::bf16_offset(s, begin - 1U, 0U, dim) == SIZE_MAX &&
              pages::bf16_offset(s, begin + rows, 0U, dim) == SIZE_MAX, "directory bounds");
        const std::array<std::uint32_t, 3> missing{UINT32_MAX, 4U, 2U};
        s.pages = missing.data();
        check(pages::bf16_offset(s, begin, 0U, dim) == SIZE_MAX &&
              pages::bf16_offset(s, begin + page_rows, 0U, dim) == SIZE_MAX, "invalid physical page");
    }
    // Widen before forming the page stride, even when a row fits uint32_t.
    constexpr std::uint32_t high = 1U << 24U;
    strix::lowprec::KvQRowSelection wide{};
    wide.pages = &high;
    wide.page_rows = 64U;
    wide.page_count = 1U;
    wide.physical_rows = (high + 1U) * wide.page_rows;
    const std::size_t expected = (std::size_t(wide.physical_rows) + std::size_t(high) * 64U + 63U) * 128U;
    check(pages::bf16_offset(wide, 63U, 1U, 128U) == expected, "wide page and head stride");
}

}  // namespace

int main() {
    splits_follow_the_lane_position();
    workspace_regions_are_disjoint_and_complete();
    step_lanes_cover_the_round_in_one_launch();
    lane_arguments_address_their_own_rows();
    wide_step_launch_keeps_the_set_tiles();
    lanes_write_distinct_caches();
    one_sequence_lanes_share_a_ring_that_holds_them();
    cohort_loads_each_tile_once();
    paged_bf16_matches_contiguous_rows();
    if (failures != 0) {
        std::printf("prepared_bf16_lanes_plan: %d failures\n", failures);
        return 1;
    }
    std::printf("prepared_bf16_lanes_plan: PASS\n");
    return 0;
}
