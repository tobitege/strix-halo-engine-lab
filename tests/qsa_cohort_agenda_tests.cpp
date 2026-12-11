// Host regression for the QSA cohort agenda (attn_core/qsa_cohort_agenda.hpp): union, order, repeats, page runs and
// tails, empty rows, the per-row refusals, the KV read counters, and the EXACT identity of the cohort route (every
// (row, slot) score computed from its entry equals the per-row score bit for bit).
#include "attn_core/qsa_cohort_agenda.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace qc = strix::attn_core::qsa_cohort;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Lists {
    unsigned stride = 0;
    std::vector<std::uint32_t> data;
    std::vector<unsigned> n;
};
Lists pack(const std::vector<std::vector<std::uint32_t>>& rows) {
    Lists l;
    for (const auto& r : rows) l.stride = std::max(l.stride, static_cast<unsigned>(r.size()));
    l.stride = std::max(l.stride, 1U);
    l.data.assign(rows.size() * l.stride, 0xffffffffU);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::copy(rows[r].begin(), rows[r].end(), l.data.begin() + static_cast<std::ptrdiff_t>(r * l.stride));
        l.n.push_back(static_cast<unsigned>(rows[r].size()));
    }
    return l;
}

// Serial oracle: union, masks, slot map, page runs and reads of a cohort route agenda.
void check_against_oracle(const qc::Agenda& a, const std::vector<std::vector<std::uint32_t>>& rows, const qc::Capacity& cap,
                          const std::string& name) {
    require(a.route == qc::Route::cohort, name + ": cohort route expected, refusal " + qc::refusal_name(a.refusal));
    std::set<std::uint32_t> all;
    std::uint64_t slots = 0;
    for (const auto& r : rows) { all.insert(r.begin(), r.end()); slots += r.size(); }
    require(a.entries.size() == all.size(), name + ": union size");
    std::size_t u = 0;
    for (const auto token : all) {
        unsigned mask = 0;
        for (std::size_t r = 0; r < rows.size(); ++r)
            if (std::find(rows[r].begin(), rows[r].end(), token) != rows[r].end()) mask |= 1U << r;
        require(a.entries[u].token == token, name + ": entry " + std::to_string(u) + " token");
        require(a.entries[u].mask == mask, name + ": entry " + std::to_string(u) + " mask");
        ++u;
    }
    for (std::size_t r = 0; r < rows.size(); ++r)
        for (std::size_t j = 0; j < rows[r].size(); ++j)
            require(a.entries[a.slot_entry[r * a.stride + j]].token == rows[r][j],
                    name + ": slot map row " + std::to_string(r) + " slot " + std::to_string(j));
    require(a.reads.per_row == slots && a.reads.cohort == all.size(), name + ": KV read counters");
    // Page runs: cover the entries in order, one page each, maximal, chunk / tail arithmetic.
    const unsigned chunk = cap.chunk ? cap.chunk : 1U;
    std::uint32_t next = 0;
    for (std::size_t i = 0; i < a.runs.size(); ++i) {
        const auto& run = a.runs[i];
        require(run.first == next && run.count > 0U, name + ": run cover");
        for (std::uint32_t e = run.first; e < run.first + run.count; ++e)
            require((cap.page_tokens ? a.entries[e].token / cap.page_tokens : 0U) == run.page, name + ": run page");
        if (i > 0) require(a.runs[i - 1U].page != run.page, name + ": run not maximal");
        require(run.chunks == (run.count + chunk - 1U) / chunk && run.tail == run.count % chunk, name + ": chunks / tail");
        next += run.count;
    }
    require(next == a.entries.size() && a.reads.page_runs == a.runs.size(), name + ": run total");
}

qc::Agenda build4(const std::vector<std::vector<std::uint32_t>>& rows, const qc::Capacity& cap) {
    const auto l = pack(rows);
    return qc::build<4U>(l.data.data(), l.stride, l.n.data(), cap);
}

void union_order_repeats_pages() {
    const qc::Capacity cap{1024U, 16U, 4U};
    const std::vector<std::vector<std::uint32_t>> rows{
        {0, 0, 1, 5, 17, 33},     // token 0 repeated (the selection may repeat its first tokens)
        {1, 2, 5, 16, 17, 18},
        {},                       // empty row: no mask bit, no slots
        {0, 3, 3, 3, 15, 16, 64}, // repeats inside a row, page boundary 15 | 16, a lone last page
    };
    const auto a = build4(rows, cap);
    check_against_oracle(a, rows, cap, "mixed");
    require(a.entries.size() == 11U, "mixed: 11 distinct tokens");
    // Repeats share one entry.
    require(a.slot_entry[0] == a.slot_entry[1], "mixed: repeated token 0 of row 0");
    require(a.slot_entry[3 * a.stride + 1] == a.slot_entry[3 * a.stride + 3], "mixed: repeated token 3 of row 3");
    // Pages of 16 tokens: {0,1,2,3,5,15} {16,17,18} {33} {64}.
    require(a.runs.size() == 4U && a.runs[0].count == 6U && a.runs[0].chunks == 2U && a.runs[0].tail == 2U,
            "mixed: first page run");
    require(a.runs[1].page == 1U && a.runs[1].count == 3U && a.runs[2].page == 2U && a.runs[3].page == 4U &&
                a.runs[3].count == 1U && a.runs[3].tail == 1U,
            "mixed: later page runs");
    for (const auto& e : a.entries) require((e.mask & 4U) == 0U, "mixed: empty row has no mask bit");
}

void empty_and_unpaged() {
    const qc::Capacity cap{8U, 0U, 16U};
    const auto none = build4({{}, {}, {}, {}}, cap);
    require(none.route == qc::Route::cohort && none.entries.empty() && none.runs.empty() && none.reads.per_row == 0U &&
                none.reads.cohort == 0U,
            "empty cohort");
    // Identical rows (dense window): one read per token instead of four; unpaged = one run, exact chunk (tail 0).
    std::vector<std::uint32_t> dense(32);
    for (std::uint32_t i = 0; i < 32U; ++i) dense[i] = i;
    const qc::Capacity wide{64U, 0U, 16U};
    const std::vector<std::vector<std::uint32_t>> rows{dense, dense, dense, dense};
    const auto a = build4(rows, wide);
    check_against_oracle(a, rows, wide, "dense");
    require(a.reads.per_row == 128U && a.reads.cohort == 32U && a.runs.size() == 1U && a.runs[0].chunks == 2U &&
                a.runs[0].tail == 0U,
            "dense: one run, two full chunks");
    for (const auto& e : a.entries) require(e.mask == 0xfU, "dense: every row in every mask");
}

void refusals() {
    const qc::Capacity cap{4U, 16U, 16U};
    const auto order = build4({{3, 1}, {}, {}, {}}, cap);
    require(order.route == qc::Route::per_row && order.refusal == qc::Refusal::order && order.entries.empty() &&
                order.reads.cohort == order.reads.per_row,
            "descending row takes the per-row route (order)");
    const auto over = build4({{0, 1, 2}, {3, 4}, {}, {}}, cap);
    require(over.route == qc::Route::per_row && over.refusal == qc::Refusal::capacity && over.reads.per_row == 5U,
            "union of 5 over capacity 4 takes the per-row route (capacity)");
    const auto fits = build4({{0, 1, 2}, {1, 2, 3}, {}, {}}, cap);
    require(fits.route == qc::Route::cohort && fits.entries.size() == 4U, "union of 4 at capacity 4 is admitted");
    std::vector<std::uint32_t> list{1, 2};
    const unsigned n_over = 3U; // more slots than the stride holds
    const auto slots = qc::build<1U>(list.data(), 2U, &n_over, cap);
    require(slots.route == qc::Route::per_row && slots.refusal == qc::Refusal::slots, "slots past the stride (slots)");
}

// EXACT identity: per-row scores (row r, slot j: dot(q_r, K[token]) in feature order) against the cohort route, which
// computes each (row, slot) from its entry. Bitwise compare.
float dot(const std::vector<float>& q, const std::vector<float>& k, unsigned dim, unsigned r, std::uint32_t token) {
    float s = 0.0F;
    for (unsigned f = 0; f < dim; ++f) s += q[r * dim + f] * k[token * dim + f];
    return s;
}
void exact_identity() {
    constexpr unsigned R = 8U, dim = 64U, tokens = 512U;
    std::mt19937 rng(1206U);
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    std::vector<float> q(R * dim), k(tokens * dim);
    for (auto& x : q) x = value(rng);
    for (auto& x : k) x = value(rng);
    for (unsigned trial = 0; trial < 50U; ++trial) {
        std::vector<std::vector<std::uint32_t>> rows(R);
        std::uniform_int_distribution<unsigned> count(0U, 96U);
        std::uniform_int_distribution<std::uint32_t> pick(0U, tokens - 1U);
        for (auto& row : rows) {
            row.resize(count(rng));
            for (auto& t : row) t = pick(rng) / (trial % 3U ? 1U : 8U); // every third trial: dense low range, many repeats
            std::sort(row.begin(), row.end());
        }
        const auto l = pack(rows);
        const qc::Capacity cap{R * 96U, 64U, 16U};
        const auto a = qc::build<R>(l.data.data(), l.stride, l.n.data(), cap);
        check_against_oracle(a, rows, cap, "random " + std::to_string(trial));
        std::vector<float> per_row(R * l.stride, 0.0F), cohort(R * l.stride, 0.0F);
        for (unsigned r = 0; r < R; ++r)
            for (unsigned j = 0; j < l.n[r]; ++j) per_row[r * l.stride + j] = dot(q, k, dim, r, rows[r][j]);
        // Cohort route: walk entries, each entry's K row once, write every slot of every masked row that maps to it.
        std::vector<unsigned> written(R * l.stride, 0U);
        for (std::uint32_t e = 0; e < a.entries.size(); ++e)
            for (unsigned r = 0; r < R; ++r) {
                if (!(a.entries[e].mask & (1U << r))) continue;
                for (unsigned j = 0; j < l.n[r]; ++j)
                    if (a.slot_entry[r * l.stride + j] == e) {
                        cohort[r * l.stride + j] = dot(q, k, dim, r, a.entries[e].token);
                        ++written[r * l.stride + j];
                    }
            }
        for (unsigned r = 0; r < R; ++r)
            for (unsigned j = 0; j < l.n[r]; ++j) require(written[r * l.stride + j] == 1U, "exact: every slot written once");
        require(std::memcmp(per_row.data(), cohort.data(), per_row.size() * sizeof(float)) == 0, "exact: bitwise scores");
    }
}
} // namespace

int main() {
    try {
        union_order_repeats_pages();
        empty_and_unpaged();
        refusals();
        exact_identity();
    } catch (const std::exception& e) {
        std::cerr << "qsa cohort agenda tests FAILED: " << e.what() << '\n';
        return 1;
    }
    std::cout << "qsa cohort agenda tests passed\n";
    return 0;
}
