#pragma once

// HIP adapter: drive the grouped decode WMMA/whole-tile bodies with the shared
// moe_core::expert_tile_plan (expert asc, assignment asc, padded tiles). The
// plan is converted to the incumbent CompactOutput layout (count, experts,
// begins, rows, slots). For a tile height equal to the incumbent height the
// tile sequence, begins, rows and slots are identical to build_compact, so the
// projection bodies read the same operands in the same order: bit-exact.
// W4A4 has no gfx1151 block-scaled MMA; this path covers BF16-activation
// NVFP4/MXFP8 weights only.
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/expert_tile_plan.hpp"

#include <cstddef>

#if defined(__HIPCC__)
#include "moe_core/compact_route_plan.hpp"
#endif

namespace strix::moe_core::hip_expert_tiles {

namespace etp = ::strix::moe_core::expert_tile_plan;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HETP_HD __host__ __device__
#else
#define STRIX_HETP_HD
#endif

// Expert of an assignment, or `experts` when the route is skipped (failed row or
// out-of-range id), matching build_compact's expert_at exclusion.
STRIX_HETP_HD inline unsigned expert_at(const unsigned* ids, const unsigned* status, unsigned top_k,
                                        unsigned experts, unsigned a) {
    if (status && status[a / top_k] != 0U) return experts;
    return ids[a] < experts ? ids[a] : experts;
}

// Fill expert e's padded block of the shared plan, starting at tile index `live`
// (padded base live * tile). Same writes as etp::build_host for that expert.
STRIX_HETP_HD inline unsigned fill_expert(const unsigned* ids, const unsigned* status, unsigned assignments,
                                          unsigned top_k, unsigned experts, unsigned e, unsigned live, etp::Plan p,
                                          unsigned* tiles, unsigned* sorted) {
    const unsigned base = live * p.tile;
    unsigned n = 0U;
    for (unsigned a = 0; a < assignments; ++a)
        if (expert_at(ids, status, top_k, experts, a) == e) sorted[base + n++] = a;
    const unsigned count_tiles = (n + p.tile - 1U) / p.tile;
    for (unsigned t = 0; t < count_tiles; ++t) {
        tiles[live + t] = e;
        const unsigned end = base + (t + 1U) * p.tile;
        tiles[p.max_ctas + live + t] = end < base + n ? end : base + n;
    }
    return count_tiles;
}

STRIX_HETP_HD inline void clear(etp::Plan p, unsigned* tiles, unsigned* sorted) {
    for (unsigned i = 0; i < p.rows; ++i) sorted[i] = etp::kEmpty;
    for (unsigned t = 0; t < p.max_ctas; ++t) {
        tiles[t] = etp::kEmpty;
        tiles[p.max_ctas + t] = 0U;
    }
}

// Host builder with route status; equals etp::build_host when status is null.
inline void build_host(const unsigned* ids, const unsigned* status, unsigned rows, unsigned top_k,
                       unsigned experts, etp::Plan p, unsigned* tiles, unsigned* sorted) {
    clear(p, tiles, sorted);
    unsigned live = 0U;
    for (unsigned e = 0; e < experts; ++e)
        live += fill_expert(ids, status, rows * top_k, top_k, experts, e, live, p, tiles, sorted);
    tiles[2U * p.max_ctas] = live;
}

// Valid rows of tile t (padded start t * tile).
STRIX_HETP_HD inline unsigned tile_count(etp::Plan p, const unsigned* tiles, unsigned t) {
    return tiles[p.max_ctas + t] - t * p.tile;
}

// Incumbent CompactOutput words: count, experts[cap], begins[cap + 1], rows[A], slots[A] (global slot).
inline void to_compact_host(etp::Plan p, const unsigned* tiles, const unsigned* sorted, unsigned top_k,
                            unsigned* count, unsigned* experts, unsigned* begins, unsigned* rows,
                            unsigned* slots) {
    const unsigned live = tiles[2U * p.max_ctas];
    unsigned pairs = 0U;
    for (unsigned t = 0; t < live; ++t) {
        experts[t] = tiles[t];
        begins[t] = pairs;
        const unsigned n = tile_count(p, tiles, t);
        for (unsigned j = 0; j < n; ++j) {
            const unsigned a = sorted[t * p.tile + j];
            rows[pairs + j] = a / top_k;
            slots[pairs + j] = a;
        }
        pairs += n;
    }
    begins[live] = pairs;
    *count = live;
}

// LDS words of the device builder: tiles_len + padded rows + per-tile begins.
constexpr unsigned shared_words(etp::Plan p) { return etp::tiles_len(p) + p.rows + p.max_ctas + 1U; }

#if defined(__HIPCC__)
// Thin plan-build kernel: one CTA builds the shared plan in LDS and publishes it
// in the incumbent compact layout. Threads >= Experts.
template<unsigned Experts, unsigned Threads>
__global__ __launch_bounds__(Threads) void build_compact_from_plan(expert_batch_decode::CompactRoutes r,
                                                                  expert_batch_decode::CompactOutput out,
                                                                  etp::Plan p) {
    static_assert(Experts <= Threads);
    extern __shared__ unsigned lds[];
    __shared__ unsigned counts[Experts], first_tile[Experts];
    unsigned* tiles = lds;
    unsigned* sorted = tiles + etp::tiles_len(p);
    unsigned* begins = sorted + p.rows;
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < p.rows; i += Threads) sorted[i] = etp::kEmpty;
    for (unsigned t = tid; t < p.max_ctas; t += Threads) {
        tiles[t] = etp::kEmpty;
        tiles[p.max_ctas + t] = 0U;
    }
    if (tid < Experts) {
        unsigned n = 0U;
        for (unsigned a = 0; a < r.assignments; ++a)
            n += expert_at(r.ids, r.status, r.top_k, Experts, a) == tid;
        counts[tid] = n;
    }
    __syncthreads();
    if (tid == 0U) {
        unsigned live = 0U;
        for (unsigned e = 0; e < Experts; ++e) {
            first_tile[e] = live;
            live += (counts[e] + p.tile - 1U) / p.tile;
        }
        tiles[2U * p.max_ctas] = live;
    }
    __syncthreads();
    if (tid < Experts && counts[tid] != 0U)
        fill_expert(r.ids, r.status, r.assignments, r.top_k, Experts, tid, first_tile[tid], p, tiles, sorted);
    __syncthreads();
    const unsigned live = tiles[2U * p.max_ctas];
    if (tid == 0U) {
        unsigned pairs = 0U;
        for (unsigned t = 0; t < live; ++t) {
            begins[t] = pairs;
            out.experts[t] = tiles[t];
            out.begins[t] = pairs;
            pairs += tile_count(p, tiles, t);
        }
        out.begins[live] = pairs;
        *out.count = live;
    }
    __syncthreads();
    for (unsigned i = tid; i < live * p.tile; i += Threads) {
        const unsigned t = i / p.tile, j = i % p.tile;
        if (j >= tile_count(p, tiles, t)) continue;
        const unsigned a = sorted[i];
        out.rows[begins[t] + j] = a / r.top_k;
        if (out.slots) out.slots[begins[t] + j] = out.local_slots ? a % r.top_k : a;
        if (out.inverse) out.inverse[a] = begins[t] + j;
    }
}

inline bool selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_HIP_EXPERT_TILE_PLAN", false, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr std::size_t kMaxSharedBytes = 48U * 1024U;

// Same routes/output contract as expert_batch_decode::enqueue_compact. Returns false
// when the plan does not fit LDS (caller keeps the incumbent planner).
template<unsigned Experts>
inline bool fits(unsigned rows, unsigned top_k, unsigned height) {
    const auto p = etp::plan_for(rows, top_k, Experts, height);
    return height != 0U && std::size_t{shared_words(p)} * sizeof(unsigned) <= kMaxSharedBytes;
}

template<unsigned Experts, unsigned Threads = (Experts + 31U) / 32U * 32U>
inline auto enqueue(expert_batch_decode::CompactRoutes routes, expert_batch_decode::CompactOutput output, unsigned rows,
                    device_plan::detail::Stream stream) {
    const auto p = etp::plan_for(rows, routes.top_k, Experts, output.tile_rows);
    build_compact_from_plan<Experts, Threads><<<1U, Threads, shared_words(p) * sizeof(unsigned), stream>>>(
        routes, output, p);
    return device_plan::detail::launch_error();
}
#endif

#undef STRIX_HETP_HD

}  // namespace strix::moe_core::hip_expert_tiles
