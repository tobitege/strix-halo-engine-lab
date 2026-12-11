#pragma once
// Home: shared (strix::attn_core::split_kv_window). Split-KV ("3D") sliding-window block attention for the DFlash
// drafter's bidirectional block: the TURBO lever STRIX_DRAFT_SPLITKV_WINDOW (default off).
//
// Algorithm:
//   - Launch: 16-key tiles, 16 packed (query row, head in group) rows per program (16 / group query rows),
//     16 key segments, grid (query blocks, KV heads, 16), 128 threads. Admitted for <= 16 block rows and a nonzero
//     window; otherwise the caller keeps the incumbent path.
//   - Segment layout: the tiles from the window's left edge to anchor + rows split into 16 equal runs; each program
//     walks its run intersected with its query block's key union.
//   - Per tile: S = dot(bf16 Q, bf16 K) with fp32 accumulation, an online softmax step with an unrounded row sum and
//     bf16 P in P @ V, initial state M = -inf, L = 1. The device body runs S and P @ V on gfx11 WMMA (bf16 operands,
//     fp32 accumulation); TURBO only, so it is held to the host statement within tolerance, not bitwise.
//   - Lanes (C > 1): launch_lanes runs the same bodies per lane of a lane block (own cache, own anchor).
//   - Reduce: per (query row, head) over the active segments: max of non-empty segments, scaled sums and outputs,
//     through the shared dense::merge_block_split_component.
//   - Half tiles (clean ring): launch_half / launch_half_lanes run kHalfQueries = 8 query rows per program, so a
//     16-row block is two programs per (KV head, segment) that load each K / V tile once for their 8 queries and
//     write the same records the 16-segment reduce reads (B in {4, 8, 16}: 1, 1, 2 half tiles). The block's own
//     K / V rows come from StagedBlock (the pass's FP32 prepared rows, rounded as the ring store rounds them), never
//     from the ring: the ring holds committed context only, so a rejected draft leaves nothing to roll back. Each
//     packed row runs the 16-row program's steps on the same operands, so the records equal the stored-ring form's
//     bit for bit (host: host_reference with program_queries / staged; tests/dflash_split_half_attention_tests.cpp).
//   - Mask: the drafter's (mask::block_range / block_row_range); scores in log2 units (Policy::kScaleLog2, exp2);
//     KV is the wrapped BF16 ring (slot = position % slots); Q is FP32 rounded to BF16 at load. Records are
//     [M, L, acc[dim]] per (query row, head, segment), the dense key-split record form.
#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/masks.hpp"
#include "strix/attn/cache_rows.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <span>
#include <vector>

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_bf16_blocks.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "attn_core/wmma_frag.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include <hip/hip_runtime.h>
#define STRIX_SKW_HD __host__ __device__
#else
#define STRIX_SKW_HD
#endif

namespace strix::attn_core::split_kv_window {

inline constexpr unsigned kTile = 16U;          // keys per tile
inline constexpr unsigned kBlockM = 16U;        // packed rows per program
inline constexpr unsigned kSegments = 16U;      // key segments per block
inline constexpr unsigned kMax3dQueryLen = 16U;  // admitted block rows
inline constexpr unsigned kThreads = 128U;      // 4 x wave32

STRIX_SKW_HD constexpr unsigned cdiv(unsigned a, unsigned b) { return (a + b - 1U) / b; }

struct Layout {
    unsigned base_tile, tiles_per_segment, active;
};

// The window's tiles of a query block ending at seq_len - 1, in 16 equal runs.
STRIX_SKW_HD constexpr Layout segment_layout(unsigned seq_len, unsigned window) {
    const unsigned reach = window + kTile;
    const unsigned base_tile = (seq_len > reach ? seq_len - reach : 0U) / kTile;
    const unsigned tiles = cdiv(seq_len, kTile) - base_tile;
    const unsigned per = cdiv(tiles, kSegments);
    return {base_tile, per, cdiv(tiles, per)};
}

// Admission for one non-causal block (the group must pack into the 16 rows).
STRIX_SKW_HD constexpr bool admits(unsigned rows, unsigned window, unsigned group) {
    return rows != 0U && rows <= kMax3dQueryLen && window != 0U && group != 0U && group <= kBlockM &&
        kBlockM % group == 0U;
}

STRIX_SKW_HD constexpr unsigned query_blocks(unsigned rows, unsigned group) { return cdiv(rows, kBlockM / group); }

// Half tiles: 8 query rows per program (group 4: two 16-row WMMA tiles, group 8: four).
inline constexpr unsigned kHalfQueries = 8U;
inline constexpr unsigned kMaxSubTiles = 4U;  // LDS bound of one program (64 packed rows)

STRIX_SKW_HD constexpr unsigned half_sub_tiles(unsigned group) { return kHalfQueries * group / kBlockM; }
STRIX_SKW_HD constexpr bool admits_half(unsigned rows, unsigned window, unsigned group) {
    return admits(rows, window, group) && kHalfQueries * group % kBlockM == 0U && half_sub_tiles(group) >= 1U &&
        half_sub_tiles(group) <= kMaxSubTiles;
}
STRIX_SKW_HD constexpr unsigned half_tiles(unsigned rows) { return cdiv(rows, kHalfQueries); }

// The block's own K / V rows of one pass, [row][kv head][dim] FP32 prepared rows of positions anchor .. anchor +
// rows - 1 (null: the block rows are read from the ring, the stored form).
struct StagedBlock {
    const float* keys = nullptr;
    const float* values = nullptr;
};

// Clean ring: only the committed keys before the anchor are read from it (at most `window` of them).
STRIX_SKW_HD constexpr bool clean_ring_holds(unsigned window, unsigned slots, bool wrapped) {
    return !wrapped || window <= slots;
}

constexpr std::size_t workspace_floats(unsigned rows, unsigned heads, unsigned dim) {
    return std::size_t{kSegments} * rows * heads * (dim + 2U);
}

// Keys visible to a query row (the drafter's mask) and their union over a q-block's rows.
STRIX_SKW_HD constexpr mask::Range row_keys(unsigned anchor, unsigned rows, unsigned row, unsigned window,
                                            bool row_window) {
    return row_window ? mask::block_row_range(anchor, rows, row, window) : mask::block_range(anchor, rows, window);
}

// The segment's tiles intersected with the q-block's key tiles.
struct TileLoop {
    unsigned lo, hi;
};
STRIX_SKW_HD constexpr TileLoop tile_loop(unsigned anchor, unsigned rows, unsigned window, bool row_window,
                                          unsigned first_row, unsigned segment) {
    const unsigned seq_len = anchor + rows;
    const Layout layout = segment_layout(seq_len, window);
    const unsigned tile_start = row_keys(anchor, rows, first_row, window, row_window).begin / kTile;
    const unsigned tile_end = cdiv(seq_len, kTile);
    const unsigned seg_lo = layout.base_tile + segment * layout.tiles_per_segment;
    const unsigned seg_hi = seg_lo + layout.tiles_per_segment;
    const unsigned lo = seg_lo > tile_start ? seg_lo : tile_start;
    const unsigned hi = seg_hi < tile_end ? seg_hi : tile_end;
    return {lo, hi > lo ? hi : lo};
}

// Record of (query row, head, segment): [M, L, acc[dim]] in log2 score units; records of one (row, head) are
// contiguous in segment order so dense::BlockSplitRecords reads them with pitch dim + 2.
STRIX_SKW_HD constexpr std::size_t record_offset(unsigned row, unsigned head, unsigned segment, unsigned heads,
                                                 unsigned dim) {
    return ((std::size_t{row} * heads + head) * kSegments + segment) * (dim + 2U);
}

struct Exp2Math {
    STRIX_SKW_HD static float exp2(float x) { return exp2f(x); }
    STRIX_SKW_HD static float fma(float a, float b, float c) { return fmaf(a, b, c); }
};

STRIX_SKW_HD inline float bf16_round(float x) { return attn::cache_rows::decode(attn::cache_rows::encode(x)); }

// Host statement of the same partition (segments, tiles, step order, bf16 operand rounding, merge). The device
// kernel's sums run in a different association order; the fixture compares the two with a tolerance.
struct HostProblem {
    const float* queries;        // [row][head][dim]
    const std::uint16_t* keys;   // [slot][kv head][dim]
    const std::uint16_t* values;
    float* output;               // [row][head][dim]
    unsigned rows, kv_heads, group, dim, anchor, window, slots;
    bool row_window;
    float scale_log2;
    unsigned program_queries = 0U;  // query rows per program (0: kBlockM / group; kHalfQueries: half tiles)
    StagedBlock staged{};           // the block's K / V outside the ring (clean ring)
};

inline void host_reference(const HostProblem& p) {
    const unsigned heads = p.kv_heads * p.group, width = p.kv_heads * p.dim;
    const unsigned block_q = p.program_queries != 0U ? p.program_queries : kBlockM / p.group;
    const unsigned packed = block_q * p.group;
    std::vector<float> records(workspace_floats(p.rows, heads, p.dim), 0.0F);
    const Layout layout = segment_layout(p.anchor + p.rows, p.window);
    // A staged block row carries the bits the ring store would hold (bf16 RNE of the prepared row).
    const auto cached = [&](const std::uint16_t* ring, const float* staged, unsigned key, std::size_t column) {
        if (staged != nullptr && key >= p.anchor)
            return bf16_round(staged[std::size_t{key - p.anchor} * width + column]);
        return attn::cache_rows::decode(ring[std::size_t{key % p.slots} * width + column]);
    };
    for (unsigned qb = 0; qb < cdiv(p.rows, block_q); ++qb)
        for (unsigned kvh = 0; kvh < p.kv_heads; ++kvh)
            for (unsigned seg = 0; seg < layout.active; ++seg) {
                const TileLoop loop = tile_loop(p.anchor, p.rows, p.window, p.row_window, qb * block_q, seg);
                for (unsigned m = 0; m < packed; ++m) {
                    const unsigned row = qb * block_q + m / p.group, head = kvh * p.group + m % p.group;
                    if (row >= p.rows) continue;
                    const mask::Range keys = row_keys(p.anchor, p.rows, row, p.window, p.row_window);
                    const float* q = p.queries + (std::size_t{row} * heads + head) * p.dim;
                    float M = mask::excluded_score, L = 1.0F;
                    std::vector<float> acc(p.dim, 0.0F);
                    for (unsigned t = loop.lo; t < loop.hi; ++t) {
                        float s[kTile];
                        float tile_max = mask::excluded_score;
                        for (unsigned j = 0; j < kTile; ++j) {
                            const unsigned key = t * kTile + j;
                            s[j] = mask::excluded_score;
                            if (key < keys.begin || key >= keys.end) continue;
                            float dot = 0.0F;
                            for (unsigned d = 0; d < p.dim; ++d)
                                dot = std::fma(bf16_round(q[d]),
                                               cached(p.keys, p.staged.keys, key, std::size_t{kvh} * p.dim + d), dot);
                            s[j] = dot * p.scale_log2;
                            tile_max = std::fmax(tile_max, s[j]);
                        }
                        const float mj = std::fmax(M, tile_max);
                        const float safe = mj > mask::excluded_score ? mj : 0.0F;
                        float l = 0.0F, pb[kTile];
                        for (unsigned j = 0; j < kTile; ++j) {
                            const float w = std::exp2(s[j] - safe);
                            l += w;
                            pb[j] = bf16_round(w);
                        }
                        const float alpha = std::exp2(M - safe);
                        L = L * alpha + l;
                        M = mj;
                        for (unsigned d = 0; d < p.dim; ++d) {
                            float pv = 0.0F;
                            for (unsigned j = 0; j < kTile; ++j) {
                                const unsigned key = t * kTile + j;
                                if (key < keys.begin || key >= keys.end) continue;
                                pv = std::fma(pb[j],
                                              cached(p.values, p.staged.values, key, std::size_t{kvh} * p.dim + d),
                                              pv);
                            }
                            acc[d] = acc[d] * alpha + pv;
                        }
                    }
                    float* r = records.data() + record_offset(row, head, seg, heads, p.dim);
                    r[0] = M;
                    r[1] = M > mask::excluded_score ? L : 0.0F;
                    for (unsigned d = 0; d < p.dim; ++d) r[2U + d] = acc[d];
                }
            }
    for (unsigned row = 0; row < p.rows; ++row)
        for (unsigned head = 0; head < heads; ++head) {
            const dense::BlockSplitRecords rec{records.data() + record_offset(row, head, 0U, heads, p.dim),
                                               p.dim + 2U, layout.active};
            for (unsigned d = 0; d < p.dim; ++d)
                p.output[(std::size_t{row} * heads + head) * p.dim + d] =
                    dense::merge_block_split_component<Exp2Math>(rec, d);
        }
}

#if defined(__HIPCC__)
// One program = (q-block, KV head, segment): the segment's 16-key tiles through gfx11 WMMA (v_wmma_f32_16x16x16_bf16,
// fp32 accumulation), an online softmax per packed row, one record. Waves w = 0..3 of the 128 threads:
//   S = Q K^T: wave w accumulates the dims [32 w, 32 w + 32) (two WMMA steps); the four partial tiles are summed in
//     wave order (((w0 + w1) + w2) + w3) per score, so the result does not depend on scheduling;
//   softmax: rows 0..15 on threads 0..15 (the host statement's step: tile max, exp2, unrounded sum, bf16 P);
//   O = P V: wave w owns the value columns [32 w, 32 w + 32) (two 16-column WMMA tiles), acc = acc * alpha + P V.
// K, V and Q are BF16 operands (K / V are the cache bits; Q rounds to nearest even at load). Masked keys load zero
// K / V and hold P = 0. The records match the scalar statement within fp32 association (the fixture's tolerance).
template <class Policy, bool RowWindow>
__device__ __forceinline__ void segment_body(const dense::PreparedBf16Args& a, unsigned anchor, unsigned qb,
                                             unsigned kvh, unsigned seg, float* records) {
    namespace tile = strix::attn_core::tile;
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group, BQ = kBlockM / G;
    constexpr unsigned kWaves = kThreads / 32U, kSteps = D / 16U, kStepsPerWave = kSteps / kWaves;
    constexpr unsigned kRowPad = D + 8U, kKeyPad = kTile + 8U;  // 16-B aligned rows, bank spread
    static_assert(D == kThreads, "one value column per thread");
    static_assert(kBlockM == 16U && kTile == 16U, "one 16 x 16 WMMA tile per step");
    static_assert(kBlockM % G == 0U && kSteps % kWaves == 0U && kStepsPerWave == 2U);
    __shared__ __align__(16) std::uint16_t q_b[kBlockM][kRowPad];
    __shared__ __align__(16) std::uint16_t k_b[kTile][kRowPad];
    __shared__ __align__(16) std::uint16_t vt_b[D][kKeyPad];  // V^T: one value column, 16 keys per row
    __shared__ __align__(16) std::uint16_t p_b[kBlockM][kKeyPad];
    __shared__ float s_part[kWaves][kBlockM][kTile + 1U];
    __shared__ float alpha_s[kBlockM];
    __shared__ unsigned lo_s[kBlockM];

    const unsigned tid = threadIdx.x, wave = tid / 32U, lane = tid % 32U, r16 = lane % 16U;
    const unsigned heads = a.kv_heads * G, width = a.kv_heads * D, seq_len = anchor + a.rows;
    const Layout layout = segment_layout(seq_len, a.window);
    if (qb * BQ >= a.rows || seg >= layout.active) return;  // uniform per program
    const TileLoop loop = tile_loop(anchor, a.rows, a.window, RowWindow, qb * BQ, seg);

    for (unsigned i = tid; i < kBlockM * D; i += kThreads) {
        const unsigned m = i / D, d = i % D, row = qb * BQ + m / G, head = kvh * G + m % G;
        q_b[m][d] = row < a.rows ? attn::cache_rows::encode(a.queries[(std::size_t{row} * heads + head) * D + d])
                                 : std::uint16_t{0};
    }
    if (tid < kBlockM) {
        const unsigned row = qb * BQ + tid / G;
        lo_s[tid] = row < a.rows ? row_keys(anchor, a.rows, row, a.window, RowWindow).begin : seq_len;
    }
    tile::Acc acc[kStepsPerWave];
    for (auto& v : acc) v = tile::acc_zero();
    float M = mask::excluded_score, L = 1.0F;  // owned by threads tid < kBlockM (row tid)

    for (unsigned t = loop.lo; t < loop.hi; ++t) {
        __syncthreads();
        for (unsigned i = tid; i < kTile * D; i += kThreads) {
            const unsigned j = i / D, d = i % D, key = t * kTile + j;
            const bool live = key >= lo_s[0] && key < seq_len;  // rows' lower bounds rise with the row
            const std::size_t at = std::size_t{a.wrapped ? key % a.cache_slots : key} * width + kvh * D + d;
            k_b[j][d] = live ? a.keys[at] : std::uint16_t{0};
            vt_b[d][j] = live ? a.values[at] : std::uint16_t{0};
        }
        __syncthreads();
        tile::Acc s = tile::acc_zero();
#pragma unroll
        for (unsigned step = wave * kStepsPerWave; step < (wave + 1U) * kStepsPerWave; ++step)
            s = tile::mma<tile::Operand::bf16>(tile::frag32(&q_b[r16][16U * step]), tile::frag32(&k_b[r16][16U * step]),
                                               s);
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) s_part[wave][tile::acc_row(e, lane)][r16] = s[e];
        __syncthreads();
        for (unsigned e = tid; e < kBlockM * kTile; e += kThreads) {
            const unsigned m = e / kTile, j = e % kTile, key = t * kTile + j;
            float dot = s_part[0][m][j];
#pragma unroll
            for (unsigned w = 1; w < kWaves; ++w) dot += s_part[w][m][j];
            const bool live = qb * BQ + m / G < a.rows && key >= lo_s[m] && key < seq_len;
            s_part[0][m][j] = live ? dot * Policy::kScaleLog2 : mask::excluded_score;
        }
        __syncthreads();
        if (tid < kBlockM) {  // softmax step for row tid
            float tile_max = mask::excluded_score;
            for (unsigned j = 0; j < kTile; ++j) tile_max = fmaxf(tile_max, s_part[0][tid][j]);
            const float mj = fmaxf(M, tile_max), safe = mj > mask::excluded_score ? mj : 0.0F;
            float l = 0.0F;
            for (unsigned j = 0; j < kTile; ++j) {
                const float w = exp2f(s_part[0][tid][j] - safe);
                l += w;
                p_b[tid][j] = attn::cache_rows::encode(w);
            }
            const float alpha = exp2f(M - safe);
            L = L * alpha + l;
            M = mj;
            alpha_s[tid] = alpha;
        }
        __syncthreads();
        const tile::Frag p = tile::frag32(&p_b[r16][0]);
#pragma unroll
        for (unsigned n = 0; n < kStepsPerWave; ++n) {
            const unsigned column = (wave * kStepsPerWave + n) * 16U + r16;
            const tile::Acc pv = tile::mma<tile::Operand::bf16>(p, tile::frag32(&vt_b[column][0]), tile::acc_zero());
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[n][e] = acc[n][e] * alpha_s[tile::acc_row(e, lane)] + pv[e];
        }
    }
#pragma unroll
    for (unsigned n = 0; n < kStepsPerWave; ++n)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned m = tile::acc_row(e, lane), row = qb * BQ + m / G, head = kvh * G + m % G;
            if (row < a.rows)
                records[record_offset(row, head, seg, heads, D) + 2U + (wave * kStepsPerWave + n) * 16U + r16] =
                    acc[n][e];
        }
    if (tid < kBlockM) {
        const unsigned row = qb * BQ + tid / G, head = kvh * G + tid % G;
        if (row < a.rows) {
            float* r = records + record_offset(row, head, seg, heads, D);
            r[0] = M;
            r[1] = M > mask::excluded_score ? L : 0.0F;
        }
    }
}

// Half-tile program (STRIX_DFLASH_SPLIT_HALF, opt-in): its own body, so segment_body above is the incumbent 16-row
// program token for token and its machine code does not depend on this one. SubTiles 16-row WMMA tiles
// (half_sub_tiles(group)) share one program and its K / V tile loads; every packed row runs segment_body's steps on
// the same operands, so the records are the stored form's bit for bit. The block's own K / V are read from `staged`
// (bf16 RNE at load, the ring store's rounding) and the ring only before the anchor.
// Failure word: this body raises none for a staged value. The stored form flags a value whose BF16 encoding is not
// finite when it stores the row; a caller of the half-tile launches raises the same flag under the same rule
// (attn::cache_rows::encodes_finite on every staged key and value) with enqueue_validate_prepared_finite over the
// pass's rows, as dflash::Resident does after launch_half / launch_half_lanes.
template <class Policy, bool RowWindow, unsigned SubTiles>
__device__ __forceinline__ void half_segment_body(const dense::PreparedBf16Args& a, unsigned anchor, unsigned qb,
                                                  unsigned kvh, unsigned seg, float* records,
                                                  StagedBlock staged) {
    namespace tile = strix::attn_core::tile;
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group, PM = kBlockM * SubTiles, BQ = PM / G;
    constexpr unsigned kWaves = kThreads / 32U, kSteps = D / 16U, kStepsPerWave = kSteps / kWaves;
    constexpr unsigned kRowPad = D + 8U, kKeyPad = kTile + 8U;  // 16-B aligned rows, bank spread
    static_assert(D == kThreads, "one value column per thread");
    static_assert(kBlockM == 16U && kTile == 16U, "one 16 x 16 WMMA tile per step");
    static_assert(kBlockM % G == 0U && kSteps % kWaves == 0U && kStepsPerWave == 2U);
    static_assert(SubTiles >= 1U && SubTiles <= kMaxSubTiles && PM <= kThreads, "one softmax row per thread");
    __shared__ __align__(16) std::uint16_t q_b[PM][kRowPad];
    __shared__ __align__(16) std::uint16_t k_b[kTile][kRowPad];
    __shared__ __align__(16) std::uint16_t vt_b[D][kKeyPad];  // V^T: one value column, 16 keys per row
    __shared__ __align__(16) std::uint16_t p_b[PM][kKeyPad];
    __shared__ float s_part[kWaves][PM][kTile + 1U];
    __shared__ float alpha_s[PM];
    __shared__ unsigned lo_s[PM];

    const unsigned tid = threadIdx.x, wave = tid / 32U, lane = tid % 32U, r16 = lane % 16U;
    const unsigned heads = a.kv_heads * G, width = a.kv_heads * D, seq_len = anchor + a.rows;
    const Layout layout = segment_layout(seq_len, a.window);
    if (qb * BQ >= a.rows || seg >= layout.active) return;  // uniform per program
    const TileLoop loop = tile_loop(anchor, a.rows, a.window, RowWindow, qb * BQ, seg);

    for (unsigned i = tid; i < PM * D; i += kThreads) {
        const unsigned m = i / D, d = i % D, row = qb * BQ + m / G, head = kvh * G + m % G;
        q_b[m][d] = row < a.rows ? attn::cache_rows::encode(a.queries[(std::size_t{row} * heads + head) * D + d])
                                 : std::uint16_t{0};
    }
    if (tid < PM) {
        const unsigned row = qb * BQ + tid / G;
        lo_s[tid] = row < a.rows ? row_keys(anchor, a.rows, row, a.window, RowWindow).begin : seq_len;
    }
    tile::Acc acc[SubTiles][kStepsPerWave];
    for (auto& sub : acc)
        for (auto& v : sub) v = tile::acc_zero();
    float M = mask::excluded_score, L = 1.0F;  // owned by threads tid < PM (row tid)

    for (unsigned t = loop.lo; t < loop.hi; ++t) {
        __syncthreads();
        for (unsigned i = tid; i < kTile * D; i += kThreads) {
            const unsigned j = i / D, d = i % D, key = t * kTile + j;
            const bool live = key >= lo_s[0] && key < seq_len;  // rows' lower bounds rise with the row
            const std::size_t at = std::size_t{a.wrapped ? key % a.cache_slots : key} * width + kvh * D + d;
            // The block's rows never enter the ring: positions at or past the anchor read the pass's rows.
            const bool own = live && key >= anchor;
            const std::size_t in = std::size_t{own ? key - anchor : 0U} * width + kvh * D + d;
            k_b[j][d] = !live ? std::uint16_t{0} : own ? attn::cache_rows::encode(staged.keys[in]) : a.keys[at];
            vt_b[d][j] = !live ? std::uint16_t{0} : own ? attn::cache_rows::encode(staged.values[in]) : a.values[at];
        }
        __syncthreads();
#pragma unroll
        for (unsigned sub = 0; sub < SubTiles; ++sub) {
            tile::Acc s = tile::acc_zero();
#pragma unroll
            for (unsigned step = wave * kStepsPerWave; step < (wave + 1U) * kStepsPerWave; ++step)
                s = tile::mma<tile::Operand::bf16>(tile::frag32(&q_b[sub * kBlockM + r16][16U * step]),
                                                   tile::frag32(&k_b[r16][16U * step]), s);
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) s_part[wave][sub * kBlockM + tile::acc_row(e, lane)][r16] = s[e];
        }
        __syncthreads();
        for (unsigned e = tid; e < PM * kTile; e += kThreads) {
            const unsigned m = e / kTile, j = e % kTile, key = t * kTile + j;
            float dot = s_part[0][m][j];
#pragma unroll
            for (unsigned w = 1; w < kWaves; ++w) dot += s_part[w][m][j];
            const bool live = qb * BQ + m / G < a.rows && key >= lo_s[m] && key < seq_len;
            s_part[0][m][j] = live ? dot * Policy::kScaleLog2 : mask::excluded_score;
        }
        __syncthreads();
        if (tid < PM) {  // softmax step for row tid
            float tile_max = mask::excluded_score;
            for (unsigned j = 0; j < kTile; ++j) tile_max = fmaxf(tile_max, s_part[0][tid][j]);
            const float mj = fmaxf(M, tile_max), safe = mj > mask::excluded_score ? mj : 0.0F;
            float l = 0.0F;
            for (unsigned j = 0; j < kTile; ++j) {
                const float w = exp2f(s_part[0][tid][j] - safe);
                l += w;
                p_b[tid][j] = attn::cache_rows::encode(w);
            }
            const float alpha = exp2f(M - safe);
            L = L * alpha + l;
            M = mj;
            alpha_s[tid] = alpha;
        }
        __syncthreads();
#pragma unroll
        for (unsigned sub = 0; sub < SubTiles; ++sub) {
            const tile::Frag p = tile::frag32(&p_b[sub * kBlockM + r16][0]);
#pragma unroll
            for (unsigned n = 0; n < kStepsPerWave; ++n) {
                const unsigned column = (wave * kStepsPerWave + n) * 16U + r16;
                const tile::Acc pv =
                    tile::mma<tile::Operand::bf16>(p, tile::frag32(&vt_b[column][0]), tile::acc_zero());
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e)
                    acc[sub][n][e] = acc[sub][n][e] * alpha_s[sub * kBlockM + tile::acc_row(e, lane)] + pv[e];
            }
        }
    }
#pragma unroll
    for (unsigned sub = 0; sub < SubTiles; ++sub)
#pragma unroll
        for (unsigned n = 0; n < kStepsPerWave; ++n)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned m = sub * kBlockM + tile::acc_row(e, lane), row = qb * BQ + m / G,
                               head = kvh * G + m % G;
                if (row < a.rows)
                    records[record_offset(row, head, seg, heads, D) + 2U + (wave * kStepsPerWave + n) * 16U + r16] =
                        acc[sub][n][e];
            }
    if (tid < PM) {
        const unsigned row = qb * BQ + tid / G, head = kvh * G + tid % G;
        if (row < a.rows) {
            float* r = records + record_offset(row, head, seg, heads, D);
            r[0] = M;
            r[1] = M > mask::excluded_score ? L : 0.0F;
        }
    }
}

// Segment reduce of one (query row, head): one thread per value column.
template <class Policy>
__device__ __forceinline__ void reduce_body(const dense::PreparedBf16Args& a, unsigned anchor, unsigned row,
                                            unsigned head, const float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = a.kv_heads * G;
    const Layout layout = segment_layout(anchor + a.rows, a.window);
    const dense::BlockSplitRecords rec{records + record_offset(row, head, 0U, heads, D), D + 2U, layout.active};
    a.output[(std::size_t{row} * heads + head) * D + threadIdx.x] =
        dense::merge_block_split_component<Exp2Math>(rec, threadIdx.x);
}

template <class Policy, bool RowWindow>
__global__ __launch_bounds__(kThreads) void segment_kernel(dense::PreparedBf16Args a, const std::uint32_t* device_anchor,
                                                          float* records) {
    segment_body<Policy, RowWindow>(a, device_anchor ? *device_anchor : a.first_position, blockIdx.x, blockIdx.y,
                                    blockIdx.z, records);
}

template <class Policy>
__global__ __launch_bounds__(Policy::Shape::dim) void reduce_kernel(dense::PreparedBf16Args a,
                                                                   const std::uint32_t* device_anchor,
                                                                   const float* records) {
    reduce_body<Policy>(a, device_anchor ? *device_anchor : a.first_position, blockIdx.x, blockIdx.y, records);
}

// Lanes: packed image row index = first_row + lane holds one block of `rows` query rows on its own cache; its
// records sit at index * workspace_floats(rows, heads, dim). Grid x = lane * q-blocks + q-block (segments) and
// lane * rows + row (reduce); the lane binding is the incumbent block launch's (dense::bind_prepared_block).
template <class Policy, bool Indirect>
__device__ __forceinline__ dense::PreparedBf16Args bind_lane(const dense::PreparedBf16Args& image,
    const attn::lanes::LaneBlock& block, unsigned lane, const attn::lanes::DeviceLaneCaches& caches,
    const attn::lanes::DeviceLanePositions& positions) {
    const unsigned index = block.first_row + lane;
    auto a = dense::bind_prepared_block<Policy>(image, index, Indirect ? caches.resolve(index) : block.lane[lane]);
    a.first_position = positions.resolve(index, a.first_position);
    return a;
}

template <class Policy, bool RowWindow, bool Indirect>
__global__ __launch_bounds__(kThreads) void segment_lanes_kernel(dense::PreparedBf16Args image,
    attn::lanes::LaneBlock block, unsigned qblocks, attn::lanes::DeviceLanePositions positions,
    attn::lanes::DeviceLaneCaches caches, float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned lane = blockIdx.x / qblocks, index = block.first_row + lane;
    const auto a = bind_lane<Policy, Indirect>(image, block, lane, caches, positions);
    segment_body<Policy, RowWindow>(a, a.first_position, blockIdx.x % qblocks, blockIdx.y, blockIdx.z,
                                    records + index * workspace_floats(image.rows, image.kv_heads * G, D));
}

template <class Policy, bool Indirect>
__global__ __launch_bounds__(Policy::Shape::dim) void reduce_lanes_kernel(dense::PreparedBf16Args image,
    attn::lanes::LaneBlock block, attn::lanes::DeviceLanePositions positions, attn::lanes::DeviceLaneCaches caches,
    const float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned lane = blockIdx.x / image.rows, index = block.first_row + lane;
    const auto a = bind_lane<Policy, Indirect>(image, block, lane, caches, positions);
    reduce_body<Policy>(a, a.first_position, blockIdx.x % image.rows, blockIdx.y,
                        records + index * workspace_floats(image.rows, image.kv_heads * G, D));
}

// Admission of the ring: a wrapped cache must hold the window and the block's rows at once (window + rows <= slots),
// or the block's stores overwrite keys its rows still read.
inline bool ring_holds(const dense::PreparedBf16Args& a) {
    return !a.wrapped || std::size_t{a.window} + a.rows <= a.cache_slots;
}

// The caller enqueues the ring stores for anchor .. anchor + rows first. device_anchor (graph replay) supplies the
// anchor at run time; the grid depends only on rows and the KV heads (fixed per captured graph).
template <class Policy, bool RowWindow>
hipError_t launch(const dense::PreparedBf16Args& args, const std::uint32_t* device_anchor, std::span<float> workspace,
                  hipStream_t stream) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = args.kv_heads * G;
    if (!Policy::valid(args) || !admits(args.rows, args.window, G) || !ring_holds(args) ||
        workspace.size() < workspace_floats(args.rows, heads, D))
        return hipErrorInvalidValue;
    const dim3 grid(query_blocks(args.rows, G), args.kv_heads, kSegments);
    hipLaunchKernelGGL((segment_kernel<Policy, RowWindow>), grid, dim3(kThreads), 0, stream, args, device_anchor,
                       workspace.data());
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    hipLaunchKernelGGL((reduce_kernel<Policy>), dim3(args.rows, heads), dim3(D), 0, stream, args, device_anchor,
                       static_cast<const float*>(workspace.data()));
    return hipGetLastError();
}

// Blocks of several lanes (C > 1): the same bodies per lane. The caller enqueues every lane's K/V stores first.
// workspace holds lanes.size() x workspace_floats(rows, heads, dim).
template <class Policy, bool RowWindow>
hipError_t launch_lanes(const dense::PreparedBf16Args& image, std::span<const attn::lanes::PreparedBf16Lane> lanes,
                        std::span<float> workspace, hipStream_t stream, attn::lanes::DeviceLanePositions positions = {},
                        attn::lanes::DeviceLaneCaches caches = {}) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = image.kv_heads * G;
    if (lanes.empty() || !image.queries || !image.output || !admits(image.rows, image.window, G) ||
        workspace.size() / workspace_floats(image.rows, heads, D) < lanes.size())
        return hipErrorInvalidValue;
    for (unsigned i = 0; i < lanes.size(); ++i)
        if (const auto lane = dense::bind_prepared_block<Policy>(image, i, lanes[i]); !Policy::valid(lane) ||
            !ring_holds(lane))
            return hipErrorInvalidValue;
    const unsigned qblocks = query_blocks(image.rows, G);
    for (unsigned i = 0; i < attn::lanes::launch_count(lanes.size()); ++i) {
        const auto block = attn::lanes::make_block(lanes, i);
        const dim3 grid(qblocks * block.count, image.kv_heads, kSegments), reduce(image.rows * block.count, heads);
        if (caches.directory) {
            hipLaunchKernelGGL((segment_lanes_kernel<Policy, RowWindow, true>), grid, dim3(kThreads), 0, stream, image,
                               block, qblocks, positions, caches, workspace.data());
            hipLaunchKernelGGL((reduce_lanes_kernel<Policy, true>), reduce, dim3(D), 0, stream, image, block,
                               positions, caches, static_cast<const float*>(workspace.data()));
        } else {
            hipLaunchKernelGGL((segment_lanes_kernel<Policy, RowWindow, false>), grid, dim3(kThreads), 0, stream,
                               image, block, qblocks, positions, caches, workspace.data());
            hipLaunchKernelGGL((reduce_lanes_kernel<Policy, false>), reduce, dim3(D), 0, stream, image, block,
                               positions, caches, static_cast<const float*>(workspace.data()));
        }
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

// Half tiles over a clean ring. Grid x = half tile (segments); the reduce is the 16-row form's (same records).
template <class Policy, bool RowWindow>
__global__ __launch_bounds__(kThreads) void half_segment_kernel(dense::PreparedBf16Args a,
    const std::uint32_t* device_anchor, StagedBlock staged, float* records) {
    half_segment_body<Policy, RowWindow, half_sub_tiles(Policy::Shape::group)>(
        a, device_anchor ? *device_anchor : a.first_position, blockIdx.x, blockIdx.y, blockIdx.z, records, staged);
}

// staged holds every lane's block rows in packed image order: lane index * rows * (kv heads * dim).
template <class Policy, bool RowWindow, bool Indirect>
__global__ __launch_bounds__(kThreads) void half_segment_lanes_kernel(dense::PreparedBf16Args image,
    attn::lanes::LaneBlock block, unsigned halves, attn::lanes::DeviceLanePositions positions,
    attn::lanes::DeviceLaneCaches caches, StagedBlock staged, float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned lane = blockIdx.x / halves, index = block.first_row + lane;
    const auto a = bind_lane<Policy, Indirect>(image, block, lane, caches, positions);
    const std::size_t rows = std::size_t{index} * image.rows * image.kv_heads * D;
    half_segment_body<Policy, RowWindow, half_sub_tiles(G)>(a, a.first_position, blockIdx.x % halves, blockIdx.y,
        blockIdx.z, records + index * workspace_floats(image.rows, image.kv_heads * G, D),
        StagedBlock{staged.keys + rows, staged.values + rows});
}

// No ring store precedes this launch: the ring holds committed context and is not written by the pass.
template <class Policy, bool RowWindow>
hipError_t launch_half(const dense::PreparedBf16Args& args, const std::uint32_t* device_anchor, StagedBlock staged,
                       std::span<float> workspace, hipStream_t stream) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = args.kv_heads * G;
    if (!Policy::valid(args) || !admits_half(args.rows, args.window, G) || !staged.keys || !staged.values ||
        !clean_ring_holds(args.window, args.cache_slots, args.wrapped) ||
        workspace.size() < workspace_floats(args.rows, heads, D))
        return hipErrorInvalidValue;
    const dim3 grid(half_tiles(args.rows), args.kv_heads, kSegments);
    hipLaunchKernelGGL((half_segment_kernel<Policy, RowWindow>), grid, dim3(kThreads), 0, stream, args, device_anchor,
                       staged, workspace.data());
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    hipLaunchKernelGGL((reduce_kernel<Policy>), dim3(args.rows, heads), dim3(D), 0, stream, args, device_anchor,
                       static_cast<const float*>(workspace.data()));
    return hipGetLastError();
}

template <class Policy, bool RowWindow>
hipError_t launch_half_lanes(const dense::PreparedBf16Args& image,
                             std::span<const attn::lanes::PreparedBf16Lane> lanes, StagedBlock staged,
                             std::span<float> workspace, hipStream_t stream,
                             attn::lanes::DeviceLanePositions positions = {},
                             attn::lanes::DeviceLaneCaches caches = {}) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = image.kv_heads * G;
    if (lanes.empty() || !image.queries || !image.output || !staged.keys || !staged.values ||
        !admits_half(image.rows, image.window, G) ||
        workspace.size() / workspace_floats(image.rows, heads, D) < lanes.size())
        return hipErrorInvalidValue;
    for (unsigned i = 0; i < lanes.size(); ++i)
        if (const auto lane = dense::bind_prepared_block<Policy>(image, i, lanes[i]); !Policy::valid(lane) ||
            !clean_ring_holds(lane.window, lane.cache_slots, lane.wrapped))
            return hipErrorInvalidValue;
    const unsigned halves = half_tiles(image.rows);
    for (unsigned i = 0; i < attn::lanes::launch_count(lanes.size()); ++i) {
        const auto block = attn::lanes::make_block(lanes, i);
        const dim3 grid(halves * block.count, image.kv_heads, kSegments), reduce(image.rows * block.count, heads);
        if (caches.directory) {
            hipLaunchKernelGGL((half_segment_lanes_kernel<Policy, RowWindow, true>), grid, dim3(kThreads), 0, stream,
                               image, block, halves, positions, caches, staged, workspace.data());
            hipLaunchKernelGGL((reduce_lanes_kernel<Policy, true>), reduce, dim3(D), 0, stream, image, block,
                               positions, caches, static_cast<const float*>(workspace.data()));
        } else {
            hipLaunchKernelGGL((half_segment_lanes_kernel<Policy, RowWindow, false>), grid, dim3(kThreads), 0, stream,
                               image, block, halves, positions, caches, staged, workspace.data());
            hipLaunchKernelGGL((reduce_lanes_kernel<Policy, false>), reduce, dim3(D), 0, stream, image, block,
                               positions, caches, static_cast<const float*>(workspace.data()));
        }
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}
#endif

}  // namespace strix::attn_core::split_kv_window

#undef STRIX_SKW_HD
