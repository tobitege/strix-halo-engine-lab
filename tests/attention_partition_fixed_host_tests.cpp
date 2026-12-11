// Host fixture of the fixed identity's attention partition (attention-partition-fixed/v2, no GPU).
//
// Under the identity every generated row runs in the lane kernels (packed_decode::flash, or flash_lanes when packed
// decode is off; prepared_bf16_attention.hpp try_launch_prepared_fixed_rows / append_prepared_bf16_lanes /
// append_prepared_bf16_step_lanes, prepared_bf16_cohort.hpp packed branch) with the per-row decode partition
// decode_key_partition(position, window) and the ascending combine. CPU emulation of that schedule in FP32 and in the
// kernel's order: a work-group holds up to 5 consecutive rows of one window (DecodeLaneTile) and walks the UNION of its
// rows' tiles of split z; a tile outside a row's own tiles is inactive for it (alpha 1, no mass, no values). It checks:
//   1. rule: per-position split count == the incumbent one-row rule (parallelism kept exactly: same grid as the
//      incumbent decode lanes), the binder's call count covers its deepest row;
//   2. row bits equal alone, in every verify block (anchor p - j, height 1..16, shifted 5-row tiles) and in every
//      cohort of M = 1..64 lanes (grid depth = deepest lane or the step capacity), windows 0 and 1024, positions
//      0..4111;
//   3. combine over every grid record == combine over the nonempty ones (empty splits are exact no-ops);
//   4. negative control: the incumbent block-union partition (flash_body block share) breaks (2).
#include "attn_core/cohort_decode_tiles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace dense = strix::attn_core::dense;
namespace mask = strix::attn_core::mask;

namespace {

int failures = 0;
void check(bool ok, const char* what, unsigned a = 0, unsigned b = 0, unsigned c = 0) {
    if (ok) return;
    if (++failures <= 12) std::printf("FAIL %s (%u, %u, %u)\n", what, a, b, c);
}

constexpr unsigned kDim = 4U;
constexpr unsigned kTileRows = 5U;  // DecodeLaneTile::count<16 / G>, G = 3 (Inkling 24 q heads / 8 kv heads)
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

float score(unsigned row, unsigned key) {
    std::uint32_t x = row * 0x9E3779B1U ^ (key + 0x7F4A7C15U) * 0x85EBCA77U;
    x ^= x >> 15; x *= 0x2C1B3C6DU; x ^= x >> 12;
    return static_cast<float>(x & 0xFFFFU) / 4096.0F - 8.0F;
}
float value(unsigned key, unsigned d) {
    std::uint32_t x = key * 0x27D4EB2DU + d * 0x165667B1U;
    x ^= x >> 13; x *= 0x5BD1E995U; x ^= x >> 15;
    return static_cast<float>(x & 0x3FFU) / 256.0F - 2.0F;
}

struct Record {
    float max = kNegInf;
    float sum = 0.0F;
    float pv[kDim]{};
    bool present() const { return sum > 0.0F; }
};

// One tile step of one row: `active` = the tile is inside the row's own split tiles (packed flash `active`).
void tile_step(Record& r, unsigned row, unsigned window, unsigned tile, bool active) {
    const unsigned lo = mask::window_lo(row, window), hi = row + 1U, key0 = tile * 16U;
    float logits[16];
    float m = r.max;
    for (unsigned j = 0; j < 16U; ++j) {
        const unsigned k = key0 + j;
        const bool visible = active && k >= lo && k < hi;
        logits[j] = visible ? score(row, k) : kNegInf;
        m = std::max(m, logits[j]);
    }
    const float alpha = active ? std::exp2(r.max - m) : 1.0F;
    float sum = 0.0F, pv[kDim]{};
    for (unsigned j = 0; j < 16U; ++j) {
        const float p = active ? std::exp2(logits[j] - m) : 0.0F;
        sum += p;
        for (unsigned d = 0; d < kDim; ++d) pv[d] += p * value(key0 + j, d);
    }
    // The tile rescales every row's prior when any row rescales; alpha 1 is an exact no-op for an inactive row.
    for (unsigned d = 0; d < kDim; ++d) r.pv[d] = r.pv[d] * alpha + (active ? pv[d] : 0.0F);
    if (active) {
        r.sum = r.sum * alpha + sum;
        r.max = m;
    }
}

struct Out {
    std::uint32_t bits[kDim];
    bool operator==(const Out& o) const { return std::memcmp(bits, o.bits, sizeof bits) == 0; }
};

// combine_body: maximum over the records, then the present ones in ascending split order.
Out merge(const std::vector<Record>& records, unsigned count) {
    float m = kNegInf;
    for (unsigned z = 0; z < count; ++z) m = std::max(m, records[z].max);
    float l = 0.0F, o[kDim]{};
    for (unsigned z = 0; z < count; ++z) {
        const auto& r = records[z];
        if (!r.present()) continue;
        const float w = std::exp2(r.max - m);
        l += w * r.sum;
        for (unsigned d = 0; d < kDim; ++d) o[d] += w * r.pv[d];
    }
    Out out{};
    for (unsigned d = 0; d < kDim; ++d) {
        const float v = o[d] / l;
        std::memcpy(&out.bits[d], &v, 4);
    }
    return out;
}

dense::DecodeKeyPartition partition(unsigned position, unsigned window) {
    return dense::decode_key_partition(position, window);
}

// packed_decode::split_tiles
std::pair<unsigned, unsigned> split_tiles(const dense::DecodeKeyPartition& p, unsigned split) {
    if (split >= p.splits) return {p.end, p.end};
    return {split == 0U ? p.begin : p.split_end(split - 1U), p.split_end(split)};
}

// Rows [first, first + rows) of one window in work-groups of up to 5 rows (the first one `lead` rows when nonzero),
// grid depth `grid`: each row's output.
std::vector<Out> lane_call(unsigned first, unsigned rows, unsigned window, unsigned grid, unsigned lead) {
    std::vector<Out> out(rows);
    std::vector<std::vector<Record>> records(rows, std::vector<Record>(grid));
    for (unsigned g0 = 0; g0 < rows;) {
        const unsigned width = std::min(g0 == 0U && lead != 0U ? lead : kTileRows, rows - g0);
        for (unsigned z = 0; z < grid; ++z) {
            unsigned lo_tile = ~0U, hi_tile = 0U;
            bool owns = false;
            for (unsigned r = 0; r < width; ++r) {
                const auto p = partition(first + g0 + r, window);
                if (z >= p.splits) continue;
                owns = true;
                const auto t = split_tiles(p, z);
                if (t.first == t.second) continue;
                lo_tile = std::min(lo_tile, t.first);
                hi_tile = std::max(hi_tile, t.second);
            }
            if (!owns) continue;
            for (unsigned r = 0; r < width; ++r) {
                const unsigned row = first + g0 + r;
                const auto p = partition(row, window);
                const auto t = split_tiles(p, z);
                auto& rec = records[g0 + r][z];
                for (unsigned tile = lo_tile; tile < hi_tile; ++tile)
                    tile_step(rec, row, window, tile, z < p.splits && tile >= t.first && tile < t.second);
            }
        }
        g0 += width;
    }
    for (unsigned r = 0; r < rows; ++r) {
        const auto p = partition(first + r, window);
        check(grid >= p.splits, "grid covers the row's own splits", first + r, grid, p.splits);
        out[r] = merge(records[r], p.splits);
        check(out[r] == merge(records[r], p.nonempty_splits()), "empty splits are no-ops", first + r, p.splits);
    }
    return out;
}

// Negative control: the incumbent flash_body block share over the call's union.
Out block_share_row(unsigned row, unsigned anchor, unsigned rows, unsigned window) {
    const unsigned splits = dense::small_row_key_splits(anchor, rows, window);
    const unsigned key_begin = mask::window_lo(anchor, window) & ~15U, last = anchor + rows - 1U;
    const unsigned tiles = (last >> 4) - (key_begin >> 4) + 1U, share = (tiles + splits - 1U) / splits;
    std::vector<Record> rec(splits);
    for (unsigned z = 0; z < splits; ++z) {
        const unsigned b = key_begin / 16U + std::min(tiles, z * share);
        const unsigned e = key_begin / 16U + std::min(tiles, (z + 1U) * share);
        for (unsigned t = b; t < e; ++t) tile_step(rec[z], row, window, t, true);
    }
    return merge(rec, splits);
}

}  // namespace

int main() {
    const unsigned top = 4096U + dense::kKeySplitMaxRows;
    const unsigned fixed = dense::configure_fixed_identity_partition();
    check(fixed == dense::kKeySplitTargetKeys && dense::fixed_identity_chunk_keys() == fixed, "process setting");

    // 1. Rule: the incumbent one-row split count at every position; a call covers its deepest row.
    for (const unsigned window : {0U, 1024U}) {
        for (unsigned p = 0; p < top; ++p) {
            const unsigned own = dense::small_row_key_splits(p, 1U, window);
            check(dense::small_row_key_splits(p, 1U, window, fixed) == own, "one row: incumbent rule", p, window);
            check(partition(p, window).splits == own, "partition = one-row rule", p, window);
            check(own == std::min(1U + (p - mask::window_lo(p, window)) / 128U, dense::kKeySplitMaxChunks),
                  "ceil(keys / 128) capped", p, window);
            for (unsigned rows = 1; rows <= dense::kKeySplitMaxRows; ++rows) {
                const unsigned call = dense::small_row_key_splits(p, rows, window, fixed);
                for (unsigned r = 0; r < rows; ++r)
                    check(call >= dense::small_row_key_splits(p + r, 1U, window), "call covers each row", p, rows, r);
            }
        }
    }

    // 2. Row bits alone == in verify blocks == in cohorts.
    unsigned pairs = 0U, breaks = 0U;
    std::vector<unsigned> positions;
    for (unsigned p = 0; p < 300U; p += 7U) positions.push_back(p);
    for (unsigned p = 300U; p < top; p += 211U) positions.push_back(p);
    positions.push_back(top - 1U);
    for (const unsigned window : {0U, 1024U}) {
        const unsigned capacity = dense::small_row_key_splits((window ? window : top) - 1U, 1U, window);
        for (const unsigned p : positions) {
            const Out alone = lane_call(p, 1U, window, partition(p, window).splits, 0U)[0];
            check(alone == lane_call(p, 1U, window, capacity, 0U)[0], "step grid depth", p, window);
            for (unsigned rows = 2; rows <= dense::kKeySplitMaxRows; ++rows) {
                for (unsigned j = 0; j < rows && j <= p; j += (rows > 8U ? 3U : 1U)) {
                    const unsigned anchor = p - j;
                    if (anchor + rows > top) continue;
                    const unsigned grid = dense::small_row_key_splits(anchor, rows, window, fixed);
                    for (const unsigned lead : {0U, 2U}) {
                        check(lane_call(anchor, rows, window, grid, lead)[j] == alone, "row in block", p, rows, j);
                        ++pairs;
                    }
                    if (!(block_share_row(p, anchor, rows, window) == alone)) ++breaks;
                }
            }
        }
        for (unsigned m = 1; m <= 64U; ++m) {
            unsigned grid = 1U;
            std::vector<unsigned> lane(m);
            for (unsigned i = 0; i < m; ++i) {
                lane[i] = (i * 977U + m * 131U) % top;
                grid = std::max(grid, dense::small_row_key_splits(lane[i], 1U, window));
            }
            for (unsigned i = 0; i < m; ++i) {
                const Out alone = lane_call(lane[i], 1U, window, partition(lane[i], window).splits, 0U)[0];
                check(lane_call(lane[i], 1U, window, grid, 0U)[0] == alone, "cohort lane", m, i);
                check(lane_call(lane[i], 1U, window, capacity, 0U)[0] == alone, "cohort step lane", m, i);
                ++pairs;
            }
        }
    }

    // 4. Negative control.
    check(breaks > 0U, "negative control: incumbent block share breaks", breaks);

    if (failures != 0) {
        std::printf("FAIL attention-partition-fixed/v2: %d failures\n", failures);
        return 1;
    }
    std::printf("PASS attention-partition-fixed/v2: own-row decode partition, splits = incumbent one-row rule at every "
                "position 0..%u; %u (row, block/cohort) cases equal to the row alone; incumbent block share breaks %u\n",
                top - 1U, pairs, breaks);
    return 0;
}
