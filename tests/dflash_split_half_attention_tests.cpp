// Split-half block attention over a clean ring (src/attn_core/split_kv_window_decode.hpp: half tiles + StagedBlock).
// Host oracle:
//   - geometry: B in {4, 8, 16} take 1, 1, 2 half tiles of 8 query rows; groups 4 and 8 pack 2 and 4 16-row tiles per
//     program; every key of every row is walked by exactly one segment of its half tile;
//   - identity: the half-tile statement that reads the block's K / V from the pass's staged rows and a ring holding
//     committed context only equals, bit for bit, the 16-row statement over a ring that stores the block rows;
//   - clean ring: the ring bytes are the same before and after a pass, so a rejected draft needs no rollback and a
//     second draft at the same anchor equals a fresh computation;
//   - meaning: the statement matches a direct double-precision softmax within the bf16-P tolerance.
#include "attn_core/split_kv_window_decode.hpp"
#include "spec/dflash/resident_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace skw = strix::attn_core::split_kv_window;
namespace mask = strix::attn_core::mask;
namespace rows = strix::attn::cache_rows;

namespace {

int failures = 0;
unsigned cases = 0U;
double worst_direct = 0.0;
void expect(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U, unsigned c = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%u %u %u)\n", what, a, b, c);
    }
}

void geometry_cases() {
    static_assert(skw::half_tiles(4U) == 1U && skw::half_tiles(8U) == 1U && skw::half_tiles(16U) == 2U);
    static_assert(skw::half_sub_tiles(4U) == 2U && skw::half_sub_tiles(8U) == 4U);
    static_assert(skw::admits_half(4U, 2047U, 8U) && skw::admits_half(8U, 2047U, 8U) &&
                  skw::admits_half(16U, 2047U, 8U) && skw::admits_half(16U, 2048U, 4U));
    static_assert(!skw::admits_half(17U, 2047U, 8U) && !skw::admits_half(16U, 0U, 8U) &&
                  !skw::admits_half(16U, 2047U, 16U) && !skw::admits_half(16U, 2047U, 1U) &&
                  !skw::admits_half(16U, 2047U, 3U));
    static_assert(skw::clean_ring_holds(2047U, 2048U, true) && skw::clean_ring_holds(2048U, 2048U, true) &&
                  !skw::clean_ring_holds(2049U, 2048U, true) && skw::clean_ring_holds(1U << 20U, 16U, false));

    using strix::spec::dflash::ResidentPlan;
    static_assert(ResidentPlan::half_tile_block(4U) && ResidentPlan::half_tile_block(8U) &&
                  ResidentPlan::half_tile_block(16U) && !ResidentPlan::half_tile_block(12U) &&
                  !ResidentPlan::half_tile_block(32U));

    // One segment per key for every row of a half tile, both mask forms.
    for (unsigned window : {1U, 15U, 16U, 17U, 511U, 1024U, 2047U, 2048U})
        for (unsigned block : {4U, 8U, 16U})
            for (unsigned anchor : {0U, 1U, 7U, 16U, 2040U, 2047U, 2048U, 2049U, 6001U, 70001U}) {
                const unsigned seq_len = anchor + block;
                const auto layout = skw::segment_layout(seq_len, window);
                for (bool row_window : {false, true})
                    for (unsigned row = 0U; row < block; ++row) {
                        const auto keys = skw::row_keys(anchor, block, row, window, row_window);
                        const unsigned first = row / skw::kHalfQueries * skw::kHalfQueries;
                        for (unsigned key = keys.begin; key < keys.end; key += (keys.end - key > 64U ? 5U : 1U)) {
                            unsigned owners = 0U;
                            for (unsigned s = 0U; s < layout.active; ++s) {
                                const auto loop = skw::tile_loop(anchor, block, window, row_window, first, s);
                                owners += key / skw::kTile >= loop.lo && key / skw::kTile < loop.hi ? 1U : 0U;
                            }
                            expect(owners == 1U, "one segment per key of a half tile", window, anchor, key);
                        }
                    }
            }
}

struct Case {
    unsigned rows, kv_heads, group, dim, anchor, window, block_capacity;
    bool row_window;
};

struct Fixture {
    Case c;
    unsigned heads, width, clean_slots, stored_slots;
    std::vector<float> queries;                    // [row][head][dim]
    std::vector<std::uint16_t> context_k, context_v;  // committed rows by absolute position [anchor][width]
    std::vector<float> block_k, block_v;           // the pass's prepared rows [row][width]

    Fixture(const Case& in, std::uint32_t seed)
        : c(in), heads(in.kv_heads * in.group), width(in.kv_heads * in.dim),
          clean_slots(in.window), stored_slots(in.window + in.block_capacity),
          queries(std::size_t{in.rows} * heads * in.dim), context_k(std::size_t{in.anchor} * width),
          context_v(context_k.size()), block_k(std::size_t{in.rows} * width), block_v(block_k.size()) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& q : queries) q = normal(rng);
        for (auto& k : context_k) k = rows::encode(normal(rng));
        for (auto& v : context_v) v = rows::encode(normal(rng));
        redraw_block(rng);
    }

    template <class Rng>
    void redraw_block(Rng& rng) {
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& k : block_k) k = normal(rng);
        for (auto& v : block_v) v = normal(rng);
    }

    // The last `slots` committed positions at slot = position % slots (what the context projection stores).
    void fill_ring(std::vector<std::uint16_t>& k, std::vector<std::uint16_t>& v, unsigned slots) const {
        k.assign(std::size_t{slots} * width, std::uint16_t{0x7fc0U});  // a NaN pattern: an unread slot must stay unread
        v.assign(k.size(), std::uint16_t{0x7fc0U});
        const unsigned first = c.anchor > slots ? c.anchor - slots : 0U;
        for (unsigned position = first; position < c.anchor; ++position)
            for (unsigned i = 0U; i < width; ++i) {
                k[std::size_t{position % slots} * width + i] = context_k[std::size_t{position} * width + i];
                v[std::size_t{position % slots} * width + i] = context_v[std::size_t{position} * width + i];
            }
    }

    [[nodiscard]] skw::HostProblem problem(const std::uint16_t* k, const std::uint16_t* v, float* out,
                                           unsigned slots) const {
        return {queries.data(), k, v, out, c.rows, c.kv_heads, c.group, c.dim, c.anchor, c.window, slots,
                c.row_window, 0.08838834764831845F * 1.4426950408889634F, 0U, {}};
    }

    // Stored form: the block rows are written to the ring first (the incumbent split-KV window pass).
    [[nodiscard]] std::vector<float> stored() const {
        std::vector<std::uint16_t> k, v;
        fill_ring(k, v, stored_slots);
        for (unsigned row = 0U; row < c.rows; ++row)
            for (unsigned i = 0U; i < width; ++i) {
                const auto at = std::size_t{(c.anchor + row) % stored_slots} * width + i;
                k[at] = rows::encode(block_k[std::size_t{row} * width + i]);
                v[at] = rows::encode(block_v[std::size_t{row} * width + i]);
            }
        std::vector<float> out(queries.size(), -1.0F);
        skw::host_reference(problem(k.data(), v.data(), out.data(), stored_slots));
        return out;
    }

    // Clean form: half tiles, the block rows staged, the ring untouched.
    [[nodiscard]] std::vector<float> clean(const std::vector<std::uint16_t>& k,
                                           const std::vector<std::uint16_t>& v) const {
        std::vector<float> out(queries.size(), -1.0F);
        auto p = problem(k.data(), v.data(), out.data(), clean_slots);
        p.program_queries = skw::kHalfQueries;
        p.staged = {block_k.data(), block_v.data()};
        skw::host_reference(p);
        return out;
    }

    // Direct softmax in double precision over each row's keys.
    [[nodiscard]] double direct_error(const std::vector<float>& got) const {
        double worst = 0.0;
        const double scale = 0.08838834764831845;  // the statement's fixed 1 / sqrt(128), in natural-log units
        const auto key_value = [&](const std::vector<std::uint16_t>& ctx, const std::vector<float>& block,
                                   unsigned key, std::size_t column) {
            if (key >= c.anchor)
                return static_cast<double>(skw::bf16_round(block[std::size_t{key - c.anchor} * width + column]));
            return static_cast<double>(rows::decode(ctx[std::size_t{key} * width + column]));
        };
        for (unsigned row = 0U; row < c.rows; ++row) {
            const auto keys = skw::row_keys(c.anchor, c.rows, row, c.window, c.row_window);
            for (unsigned head = 0U; head < heads; ++head) {
                const unsigned kvh = head / c.group;
                const float* q = queries.data() + (std::size_t{row} * heads + head) * c.dim;
                std::vector<double> score(keys.end - keys.begin);
                double top = -1e300;
                for (unsigned key = keys.begin; key < keys.end; ++key) {
                    double dot = 0.0;
                    for (unsigned d = 0U; d < c.dim; ++d)
                        dot += static_cast<double>(skw::bf16_round(q[d])) *
                               key_value(context_k, block_k, key, std::size_t{kvh} * c.dim + d);
                    score[key - keys.begin] = dot * scale;
                    top = std::max(top, score[key - keys.begin]);
                }
                double sum = 0.0;
                for (auto& s : score) {
                    s = std::exp(s - top);
                    sum += s;
                }
                for (unsigned d = 0U; d < c.dim; ++d) {
                    double value = 0.0;
                    for (unsigned key = keys.begin; key < keys.end; ++key)
                        value += score[key - keys.begin] / sum *
                                 key_value(context_v, block_v, key, std::size_t{kvh} * c.dim + d);
                    const double diff = std::abs(
                        value - static_cast<double>(got[(std::size_t{row} * heads + head) * c.dim + d]));
                    worst = std::max(worst, diff);
                }
            }
        }
        return worst;
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void identity_case(const Case& c, std::uint32_t seed, bool direct) {
    Fixture f(c, seed);
    std::vector<std::uint16_t> ring_k, ring_v;
    f.fill_ring(ring_k, ring_v, f.clean_slots);
    const auto ring_k_before = ring_k, ring_v_before = ring_v;

    const auto stored = f.stored();
    const auto clean = f.clean(ring_k, ring_v);
    expect(same_bits(stored, clean), "half tiles over the clean ring == stored 16-row form, bitwise", c.rows,
           c.anchor, c.window);
    for (const float x : clean)
        if (!(x - x == 0.0F)) {
            expect(false, "finite output (no unread ring slot entered)", c.rows, c.anchor, c.window);
            break;
        }
    ++cases;
    if (direct) {
        // bf16 P: a relative 2^-9 per term on values of a few sigma.
        const double error = f.direct_error(clean);
        expect(error < 1e-2, "half tiles match the direct softmax", c.rows, c.anchor, c.window);
        worst_direct = std::max(worst_direct, error);
    }

    // A rejected draft: the ring was not written, and a second draft at the same anchor is a fresh computation.
    expect(ring_k == ring_k_before && ring_v == ring_v_before, "the pass leaves the ring untouched", c.rows,
           c.anchor, c.window);
    std::mt19937 rng(seed ^ 0x9e3779b9U);
    f.redraw_block(rng);
    const auto second_clean = f.clean(ring_k, ring_v);
    expect(same_bits(f.stored(), second_clean), "a second draft after a rejection needs no rollback", c.rows,
           c.anchor, c.window);
    expect(!same_bits(clean, second_clean), "the second draft differs (the staged rows are read)", c.rows, c.anchor,
           c.window);
}

}  // namespace

int main() {
    geometry_cases();

    // Sweep (small head dim): dynamic B in {4, 8, 16} and ragged rows, GQA 4 and 8, both mask forms, anchors below
    // one window, at tile and ring wrap boundaries and far past the wrap.
    std::uint32_t seed = 1U;
    for (unsigned group : {4U, 8U})
        for (unsigned block : {4U, 8U, 16U, 3U, 9U, 13U})
            for (bool row_window : {false, true})
                for (unsigned anchor : {0U, 5U, 16U, 255U, 256U, 257U, 300U, 511U, 1000U, 4099U}) {
                    const unsigned window = row_window ? 256U : 255U;  // a 256-slot ring, as attention_window() gives
                    identity_case({block, 2U, group, 16U, anchor, window, 16U, row_window}, seed++, anchor < 600U);
                }
    for (unsigned window : {1U, 15U, 16U, 17U, 33U, 100U})
        for (unsigned anchor : {0U, 1U, 31U, 32U, 97U, 1234U})
            identity_case({16U, 1U, 8U, 16U, anchor, window, 16U, (anchor & 1U) != 0U}, seed++, true);

    // The Qwen4 drafter geometry: 16 query heads over 2 KV heads (group 8), head dim 128, block 16 as two half tiles
    // over a 2,048-slot ring, the anchor past the wrap.
    identity_case({16U, 2U, 8U, 128U, 5000U, 2047U, 16U, false}, 0xabcdU, true);
    identity_case({16U, 2U, 8U, 128U, 2048U, 2048U, 16U, true}, 0xabceU, false);
    identity_case({8U, 2U, 8U, 128U, 3000U, 2047U, 16U, false}, 0xabcfU, false);
    identity_case({4U, 2U, 8U, 128U, 2051U, 2047U, 16U, false}, 0xabd0U, false);
    // The Inkling2 geometry: group 4, block 8.
    identity_case({8U, 8U, 4U, 128U, 2600U, 2047U, 8U, false}, 0xabd1U, false);

    std::printf("dflash split-half attention: %u cases bitwise, direct softmax max_abs=%.3g\n", cases,
                worst_direct);
    if (failures == 0) {
        std::puts("dflash split-half attention: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash split-half attention: %d failure(s)\n", failures);
    return 1;
}
