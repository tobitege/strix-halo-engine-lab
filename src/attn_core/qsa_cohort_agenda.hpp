#pragma once
// Shared attention core, vendor-free (host + CUDA/HIP device): the cohort agenda of selected-key (QSA) prefill attention.
//
// A cohort is R neighbouring query rows of one prefill group. Each row r selected n[r] KV tokens (its slots 0..n[r]-1,
// non-decreasing; the selection may repeat a token). The per-row route reads K/V once per (row, slot). The cohort route
// reads them once per DISTINCT token of the cohort: the agenda is the ascending union of the rows' tokens, each entry
// with an R-bit row mask, plus the inverse map (row, slot) -> entry.
//
// Identity (EXACT): the agenda only changes which work-item loads a K/V row, never what a slot computes. Every (row,
// slot) is produced from exactly one entry carrying the slot's own token, and its score / output contribution is written
// at the row's own slot, so per-slot products and the row-ordered softmax and value sums are those of the per-row route.
// A body that keeps those per-slot trees (attention_score_rows_wave_kernel, attention_output_body) stays bitwise; a body
// that re-associates across slots or entries (chunked WMMA sums) is a FAST/TURBO identity and is gated as such.
//
// Union build (parallel, no serial merge; the rank form of strix/attn_rowgroup_union.hpp extended to repeats):
//   - slot j of row r OWNS its token x when it is the first slot of x in row r and no lower row holds x;
//   - pre[r][j] = owned slots among row r's first j slots (exclusive prefix, pre[r][n[r]] = row total);
//   - the entry index of any token x is sum over rows q of pre[q][lower_bound(row q, x)] (distinct owned tokens below x);
//   - the mask of an owned token is bit r plus every higher row holding it (rowgroup::rank_and_mask).
// The slots of x in row q are [lower_bound, upper_bound) of row q: repeats map to the same entry.
//
// Admission (resolve the route, never a silent change): the cohort route needs 1..32 rows (one mask bit each),
// non-decreasing rows, at most 65535 slots per row (16-bit prefix table) and a union within the caller's entry capacity
// (scratch / LDS). Anything else takes the per-row route, with the refusal named.
//
// Paged KV: entries are walked in ascending order, so consecutive entries on one KV page form a run; a run is consumed
// in matrix chunks of `chunk` entries with a tail of count % chunk (0 = no partial chunk). The counts let receipts
// state the KV rows read by each route (per-row: sum n[r]; cohort: union size) and the page touches.
#include "strix/attn_rowgroup_union.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::attn_core::qsa_cohort {
namespace rowgroup = ::strix::attn::rowgroup;

constexpr unsigned kMaxRows = 32U;          // one row-mask bit per cohort row
constexpr unsigned kMaxSlotsPerRow = 65535U; // pre[] is 16-bit (rowgroup::rank_and_mask)

// Number of entries of the non-decreasing list a[0..n) that are <= x.
STRIX_RG_HD unsigned upper_bound(const std::uint32_t* a, unsigned n, std::uint32_t x) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
        const unsigned mid = (lo + hi) >> 1U;
        if (a[mid] <= x) lo = mid + 1U; else hi = mid;
    }
    return lo;
}
STRIX_RG_HD bool non_decreasing(const std::uint32_t* a, unsigned n) {
    for (unsigned j = 1; j < n; ++j)
        if (a[j] < a[j - 1U]) return false;
    return true;
}
// Slot j of row r owns its token (first slot of the token in row r, no lower row holds it).
STRIX_RG_HD bool owns(const std::uint32_t* lists, unsigned stride, const unsigned* n, unsigned r, unsigned j) {
    const std::uint32_t* a = lists + r * stride;
    return (j == 0U || a[j - 1U] != a[j]) && rowgroup::owned(lists, stride, n, r, a[j]);
}
// Entry index of token x (any token of the cohort): distinct owned tokens below x.
STRIX_RG_HD unsigned entry_of(const std::uint32_t* lists, unsigned stride, const unsigned* n, const std::uint16_t* pre,
                              unsigned pre_stride, unsigned rows, std::uint32_t x) {
    unsigned rank = 0;
    for (unsigned q = 0; q < rows; ++q) rank += pre[q * pre_stride + rowgroup::lower_bound(lists + q * stride, n[q], x)];
    return rank;
}

enum class Route : std::uint8_t { cohort, per_row };
enum class Refusal : std::uint8_t { none, rows, order, slots, capacity };
inline const char* refusal_name(Refusal why) {
    switch (why) {
    case Refusal::none: return "none";
    case Refusal::rows: return "rows";
    case Refusal::order: return "order";
    case Refusal::slots: return "slots";
    case Refusal::capacity: return "capacity";
    }
    return "unknown";
}
struct Capacity {
    unsigned entries = 0;     // union entries the cohort scratch / LDS holds
    unsigned page_tokens = 0; // KV tokens per page (0 = one unpaged range)
    unsigned chunk = 16U;     // entries per matrix chunk of the attention body
};
struct Entry { std::uint32_t token = 0, mask = 0; };
struct PageRun { std::uint32_t page = 0, first = 0, count = 0, chunks = 0, tail = 0; };
struct KvReads { std::uint64_t per_row = 0, cohort = 0, page_runs = 0; };
struct Agenda {
    Route route = Route::per_row;
    Refusal refusal = Refusal::none;
    unsigned rows = 0, stride = 0;
    std::vector<Entry> entries;              // ascending distinct tokens of the cohort
    std::vector<std::uint32_t> slot_entry;   // row r, slot j -> entry index, at r * stride + j
    std::vector<PageRun> runs;               // ascending page runs of entries
    KvReads reads;
};

// Host builder (reference for the device builder, which runs the same primitives one work-item per (row, slot)).
// lists: row r at lists + r * stride, n[r] slots. Returns the agenda; route per_row carries the refusal and only reads.
template <unsigned R>
Agenda build(const std::uint32_t* lists, unsigned stride, const unsigned* n, const Capacity& capacity) {
    static_assert(R >= 1U && R <= kMaxRows, "one mask bit per cohort row");
    Agenda out;
    out.rows = R;
    out.stride = stride;
    for (unsigned r = 0; r < R; ++r) out.reads.per_row += n[r];
    const auto refuse = [&](Refusal why) { out.route = Route::per_row; out.refusal = why; out.reads.cohort = out.reads.per_row; return out; };
    for (unsigned r = 0; r < R; ++r) {
        if (n[r] > stride || n[r] > kMaxSlotsPerRow) return refuse(Refusal::slots);
        if (!non_decreasing(lists + r * stride, n[r])) return refuse(Refusal::order);
    }
    const unsigned pre_stride = stride + 1U;
    std::vector<std::uint16_t> pre(static_cast<std::size_t>(R) * pre_stride, 0U);
    unsigned total = 0;
    for (unsigned r = 0; r < R; ++r) {
        unsigned owned = 0;
        for (unsigned j = 0; j < n[r]; ++j) {
            pre[r * pre_stride + j] = static_cast<std::uint16_t>(owned);
            owned += owns(lists, stride, n, r, j) ? 1U : 0U;
        }
        pre[r * pre_stride + n[r]] = static_cast<std::uint16_t>(owned);
        total += owned;
    }
    if (total > capacity.entries) return refuse(Refusal::capacity);
    out.route = Route::cohort;
    out.entries.assign(total, Entry{});
    for (unsigned r = 0; r < R; ++r)
        for (unsigned j = 0; j < n[r]; ++j) {
            if (!owns(lists, stride, n, r, j)) continue;
            unsigned mask = 0;
            const unsigned at = rowgroup::rank_and_mask<R>(lists, stride, n, pre.data(), pre_stride, r, j, mask);
            out.entries[at] = Entry{lists[r * stride + j], mask};
        }
    out.slot_entry.assign(static_cast<std::size_t>(R) * stride, 0U);
    for (unsigned r = 0; r < R; ++r)
        for (unsigned j = 0; j < n[r]; ++j)
            out.slot_entry[r * stride + j] = entry_of(lists, stride, n, pre.data(), pre_stride, R, lists[r * stride + j]);
    const unsigned chunk = capacity.chunk ? capacity.chunk : 1U;
    for (unsigned u = 0; u < total;) {
        const std::uint32_t page = capacity.page_tokens ? out.entries[u].token / capacity.page_tokens : 0U;
        unsigned end = u + 1U;
        while (end < total && (capacity.page_tokens ? out.entries[end].token / capacity.page_tokens : 0U) == page) ++end;
        const unsigned count = end - u;
        out.runs.push_back(PageRun{page, u, count, (count + chunk - 1U) / chunk, count % chunk});
        u = end;
    }
    out.reads.cohort = total;
    out.reads.page_runs = out.runs.size();
    return out;
}

}  // namespace strix::attn_core::qsa_cohort
