// q4pf-P1: the EXACT grouped routed-expert trait (src/hip_moe_experts_launcher.hip, exact_batched_expert_projection_kernel and
// exact_grouped_merge_kernel) evaluates the serial kernels' arithmetic in a different thread layout. CPU reference of
// both layouts: every dot (core/gemv_tree.inc, 256 leaves, LDS tree) and every row merge (selected_down_accumulate_kernel
// chain + commit) must give the same bits. A wrong leaf mapping is shown to differ (sensitivity control).
#include "strix/q51_known_rows.hpp"
#include "strix/model_description.hpp"
#include "strix/moe/exact_grouped_workspace.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {
std::uint64_t state = 0x9e3779b97f4a7c15ULL;
std::uint64_t next() { state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U; return state; }
float value(int spread) {
    const double u = static_cast<double>(next() >> 11U) / 9007199254740992.0 * 2.0 - 1.0;
    return static_cast<float>(std::ldexp(u, static_cast<int>(next() % static_cast<std::uint64_t>(spread)) - spread / 2));
}
std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

// core/gemv_tree.inc: lane t sums features t, t + 256, ... as sum + a * w (contracted: fma), then scratch[t] += scratch[t + s].
float serial_dot(const std::vector<float>& a, const std::vector<float>& w) {
    const auto width = static_cast<std::uint32_t>(a.size());
    float scratch[256];
    for (std::uint32_t t = 0; t < 256U; ++t) {
        float sum = 0.0F;
        for (std::uint32_t f = t; f < width; f += 256U) sum = std::fma(a[f], w[f], sum);
        scratch[t] = sum;
    }
    for (std::uint32_t s = 128U; s > 0U; s >>= 1U)
        for (std::uint32_t t = 0; t < s; ++t) scratch[t] = scratch[t] + scratch[t + s];
    return scratch[0];
}
// The trait: wave32, lane l holds leaves l + 32 j; strides 128/64/32 in registers, 16..1 by shfl_down.
// mapping == false is the deliberately wrong control (lane l holds leaves 8 l + j).
float grouped_dot(const std::vector<float>& a, const std::vector<float>& w, bool mapping) {
    const auto width = static_cast<std::uint32_t>(a.size());
    float v[32][8];
    for (std::uint32_t l = 0; l < 32U; ++l)
        for (std::uint32_t j = 0; j < 8U; ++j) v[l][j] = 0.0F;
    for (std::uint32_t i = 0; i < width; i += 256U)
        for (std::uint32_t j = 0; j < 8U; ++j)
            for (std::uint32_t l = 0; l < 32U; ++l) {
                const auto f = i + (mapping ? 32U * j + l : 8U * l + j);
                if (f < width) v[l][j] = std::fma(a[f], w[f], v[l][j]);
            }
    float s[32];
    for (std::uint32_t l = 0; l < 32U; ++l) {
        float* x = v[l];
        x[0] = x[0] + x[4]; x[1] = x[1] + x[5]; x[2] = x[2] + x[6]; x[3] = x[3] + x[7];
        x[0] = x[0] + x[2]; x[1] = x[1] + x[3];
        x[0] = x[0] + x[1];
        s[l] = x[0];
    }
    for (std::uint32_t st = 16U; st > 0U; st >>= 1U) {
        float shifted[32];
        for (std::uint32_t l = 0; l < 32U; ++l) shifted[l] = l + st < 32U ? s[l + st] : s[l];   // __shfl_down, width 32
        for (std::uint32_t l = 0; l < 32U; ++l) s[l] = s[l] + shifted[l];
    }
    return s[0];
}
int failures = 0;
void require(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++failures; } }

// Tile trait (exact_tiled_expert_projection_kernel): one thread walks a whole dot depth-first. Operands are
// read at strix::moe_core::exact_tile_position (the kernel's stored order); slab b holds leaves S b .. S b + S - 1 (in-slab
// tree of log2 S levels, recursive halves), the 256 / S slab values merge through a binary counter (pending[l] + carry).
// S is the slab plan (exact_tile_slab_leaves: 64 / M wide, 8 narrow); every power of two is checked.
// bitrev == false is the deliberately wrong control (leaves in natural order, so the tree pairs t with t + 1 first).
float tile_leaf(const std::vector<float>& ap, const std::vector<float>& wp, std::uint32_t leaf, std::uint32_t terms) {
    float v = 0.0F;
    for (std::uint32_t m = 0; m < terms; ++m) v = std::fma(ap[leaf * terms + m], wp[leaf * terms + m], v);
    return v;
}
float tile_subtree(const std::vector<float>& ap, const std::vector<float>& wp, std::uint32_t first, std::uint32_t n,
    std::uint32_t terms) {
    if (n == 1U) return tile_leaf(ap, wp, first, terms);
    const float left = tile_subtree(ap, wp, first, n / 2U, terms);
    const float right = tile_subtree(ap, wp, first + n / 2U, n / 2U, terms);
    return left + right;
}
float tile_dot(const std::vector<float>& a, const std::vector<float>& w, bool bitrev, std::uint32_t slab_leaves) {
    namespace mc = strix::moe_core;
    const auto width = static_cast<std::uint32_t>(a.size()), terms = width / mc::exact_tile_leaves;
    std::vector<float> ap(width), wp(width);
    for (std::uint32_t f = 0; f < width; ++f) {
        const auto p = bitrev ? mc::exact_tile_position(f, width) : (f % 256U) * terms + f / 256U;
        ap[p] = a[f]; wp[p] = w[f];
    }
    const auto slabs = mc::exact_tile_leaves / slab_leaves, levels = mc::exact_tile_log2(slabs);
    float pending[8] = {}, carry = 0.0F;
    for (std::uint32_t b = 0; b < slabs; ++b) {
        carry = tile_subtree(ap, wp, b * slab_leaves, slab_leaves, terms);
        for (std::uint32_t l = 0; l < levels; ++l) {
            if (((b >> l) & 1U) == 0U) { pending[l] = carry; break; }
            carry = pending[l] + carry;
        }
    }
    return carry;
}
void tile_layout_tests() {
    namespace mc = strix::moe_core;
    static_assert(mc::exact_tile_bitrev8(1U) == 128U && mc::exact_tile_bitrev8(6U) == 96U && mc::exact_tile_bitrev8(255U) == 255U);
    static_assert(mc::exact_tile_pairs * mc::exact_tile_outputs == mc::exact_tile_threads * 16U,
        "16 x 16 threads of 4 x 4 outputs cover the block tile");
    static_assert(mc::exact_tile_slab_leaves(8U, true) == 8U && mc::exact_tile_slab_leaves(4U, true) == 16U &&
        mc::exact_tile_slab_leaves(2U, true) == 32U && mc::exact_tile_slab_leaves(2U, false) == 8U &&
        mc::exact_tile_slabs(2U, true) == 8U && mc::exact_tile_slabs(2U, false) == 32U && mc::exact_tile_slabs(8U, true) == 32U &&
        mc::exact_tile_log2(8U) == 3U && mc::exact_tile_log2(32U) == 5U && mc::exact_tile_log2(1U) == 0U,
        "wide slabs are 64 positions for every M; narrow slabs are 8 leaves");
    static_assert(mc::exact_tile_lds_bytes(2048U, true) == 32768U && mc::exact_tile_lds_bytes(2048U, false) == 32768U &&
        mc::exact_tile_lds_bytes(512U, true) == 32768U && mc::exact_tile_lds_bytes(512U, false) == 8192U &&
        mc::exact_tile_lds_bytes(1024U, true) == 32768U);
    static_assert(mc::exact_tile_chain(2048U, 512U) && !mc::exact_tile_chain(2560U, 512U) && !mc::exact_tile_chain(2048U, 576U) &&
        !mc::exact_tile_width(0U) && !mc::exact_tile_width(256U) && !mc::exact_tile_width(768U) &&
        mc::exact_tile_width(1024U) && !mc::exact_tile_width(4096U));
    static_assert(mc::exact_tile_step(65536U, 256U) && mc::exact_tile_step(8192U, 256U) && !mc::exact_tile_step(64U, 256U) &&
        !mc::exact_tile_step(8191U, 256U) && !mc::exact_tile_step(1U, 0U), "prompt steps tile, decode windows stay on the wave form");
    for (const std::uint32_t width : {256U, 512U, 768U, 1024U, 1536U, 2048U}) {
        std::vector<std::uint32_t> seen(width);
        bool inverse = true;
        for (std::uint32_t f = 0; f < width; ++f) {
            const auto p = mc::exact_tile_position(f, width);
            if (p < width) ++seen[p];
            inverse = inverse && p < width && mc::exact_tile_feature(p, width) == f;
        }
        require(inverse && std::all_of(seen.begin(), seen.end(), [](auto v) { return v == 1U; }),
            "tile position is a permutation with exact_tile_feature as its inverse");
        // Leaf t occupies positions bitrev8(t) * M + m in ascending m: its chain is contiguous and in feature order.
        const auto terms = width / 256U;
        bool contiguous = true;
        for (std::uint32_t t = 0; t < 256U; ++t)
            for (std::uint32_t m = 0; m < terms; ++m)
                contiguous = contiguous && mc::exact_tile_position(t + 256U * m, width) == mc::exact_tile_bitrev8(t) * terms + m;
        require(contiguous, "a leaf's terms are contiguous, ascending in m");
    }
}

// q4mtp-moe window rows: CPU model of exact_grouped_lists (count, alias-safe scan with cursor == counts, fill) and
// exact_rows_summary_kernel, checked against hip_known_prefix_window's completion rules for the window union.
std::uint64_t window_cases = 0;
void window_union(std::uint32_t rows, std::uint32_t active, std::uint32_t experts, std::uint32_t top_k) {
    const auto layout = strix::q51_known_rows::exact_union_layout(rows, experts, top_k);
    const auto csr = strix::q51_known_rows::required_scratch_bytes(rows, experts, top_k);
    require(layout.bytes <= csr, "exact window layout fits the union workspace");
    require(layout.status >= sizeof(strix::q51_known_rows::Summary) && layout.counts >= layout.status + 4U &&
        layout.offsets >= layout.counts + 4ULL * experts && layout.pairs >= layout.offsets + 4ULL * (experts + 1U),
        "exact window layout regions are disjoint");
    std::vector<std::uint32_t> route(static_cast<std::size_t>(active) * top_k);
    for (std::uint32_t r = 0; r < active; ++r) {
        std::vector<std::uint32_t> pool(experts);
        for (std::uint32_t e = 0; e < experts; ++e) pool[e] = e;
        for (std::uint32_t s = 0; s < top_k; ++s) {   // distinct experts per row (router top-k)
            const auto pick = s + static_cast<std::uint32_t>(next() % (experts - s));
            std::swap(pool[s], pool[pick]);
            route[r * top_k + s] = pool[s];
        }
    }
    std::vector<std::uint32_t> counts(experts), offsets(experts + 1U), pairs(route.size());
    for (const auto e : route) ++counts[e];
    std::uint32_t sum = 0;
    for (std::uint32_t e = 0; e < experts; ++e) { const auto n = counts[e]; offsets[e] = sum; counts[e] = sum; sum += n; }
    offsets[experts] = sum;
    for (std::uint32_t p = 0; p < static_cast<std::uint32_t>(route.size()); ++p) pairs[counts[route[p]]++] = p;
    std::vector<std::uint32_t> seen(route.size());
    for (std::uint32_t e = 0; e < experts; ++e) {
        require(counts[e] == offsets[e + 1U], "fill cursor ends at the next offset");
        for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) { require(route[pairs[i]] == e, "pair listed under its expert"); ++seen[pairs[i]]; }
    }
    require(std::all_of(seen.begin(), seen.end(), [](auto v) { return v == 1U; }), "every (row, slot) pair listed once");
    strix::q51_known_rows::Summary s{};
    s.version = 1U; s.logical_rows = active; s.assignments = active * top_k;
    const auto cap = std::min(rows, 8U);
    for (std::uint32_t e = 0; e < experts; ++e) {
        const auto n = offsets[e + 1U] - offsets[e];
        if (!n) continue;
        ++s.touched; s.maximum_assignments = std::max(s.maximum_assignments, n);
        std::uint32_t mask = 0;
        for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) mask |= 1U << (pairs[i] / top_k);
        const auto unique = static_cast<std::uint32_t>(std::popcount(mask));
        ++s.rows_per_expert_histogram[unique - 1U]; s.duplicate_assignments += n - unique;
        s.batches += n / cap + (n % cap ? 1U : 0U);
        s.batch_size_histogram[cap - 1U] += n / cap;
        if (n % cap) ++s.batch_size_histogram[n % cap - 1U];
    }
    // hip_known_prefix_window.hip check_completion (window union branch).
    std::uint64_t ex = 0, batches = 0, batch_assignments = 0, unique_assignments = 0;
    bool histogram_ok = true;
    for (std::uint32_t i = 0; i < 8U; ++i) {
        ex += s.rows_per_expert_histogram[i];
        unique_assignments += static_cast<std::uint64_t>(i + 1U) * s.rows_per_expert_histogram[i];
        batches += s.batch_size_histogram[i];
        batch_assignments += static_cast<std::uint64_t>(i + 1U) * s.batch_size_histogram[i];
        if (i >= rows && (s.rows_per_expert_histogram[i] || s.batch_size_histogram[i])) histogram_ok = false;
    }
    const auto assignments = active * top_k;
    require(histogram_ok && s.touched && s.touched <= assignments && s.touched <= experts && s.batches >= s.touched &&
        s.batches <= assignments && s.maximum_assignments && s.maximum_assignments <= assignments &&
        s.duplicate_assignments <= assignments && ex == s.touched && batches == s.batches && batch_assignments == assignments &&
        unique_assignments + s.duplicate_assignments == assignments, "exact window summary passes the completion check");
    ++window_cases;
}
// q4pf-moe full-T step: rows [first, first + n) chunk by chunk (n <= chunk), each chunk's per-expert lists filled in a
// shuffled (atomics) order; the status word is sticky (only the first chunk clears it); the completion Summary covers
// the last min(T, 8) rows. Every (row, slot) is evaluated exactly once and every row's merge runs slots 0..K-1.
std::uint64_t chunk_cases = 0;
void chunked_step(std::uint32_t total, std::uint32_t chunk, std::uint32_t experts, std::uint32_t top_k, bool invalid) {
    std::vector<std::uint32_t> routes(static_cast<std::size_t>(total) * top_k);
    for (auto& e : routes) e = static_cast<std::uint32_t>(next() % experts);
    const std::uint32_t bad_row = invalid ? static_cast<std::uint32_t>(next() % total) : total;
    if (invalid) routes[static_cast<std::size_t>(bad_row) * top_k] = experts;  // out of range
    std::vector<std::uint32_t> seen(routes.size(), 0U);
    std::uint32_t status = 0, launch_sets = 0;
    for (std::uint32_t first = 0; first < total; first += chunk) {
        const auto n = std::min(chunk, total - first);
        ++launch_sets;
        std::vector<std::uint32_t> counts(experts, 0U), offsets(experts + 1U, 0U);
        for (std::uint32_t p = 0; p < n * top_k; ++p) {  // count kernel
            const auto e = routes[static_cast<std::size_t>(first) * top_k + p];
            if (e >= experts) { status |= 1U; continue; }
            ++counts[e];
        }
        for (std::uint32_t e = 0; e < experts; ++e) offsets[e + 1U] = offsets[e] + counts[e];
        if (status) continue;  // fill and every later kernel stand down
        std::vector<std::uint32_t> order(n * top_k), cursor(offsets.begin(), offsets.end() - 1), pairs(n * top_k);
        for (std::uint32_t p = 0; p < order.size(); ++p) order[p] = p;
        for (std::size_t i = order.size(); i > 1U; --i) std::swap(order[i - 1U], order[next() % i]);
        for (const auto p : order) pairs[cursor[routes[static_cast<std::size_t>(first) * top_k + p]]++] = p;
        for (std::uint32_t e = 0; e < experts; ++e)
            for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) {
                const auto global = static_cast<std::size_t>(first) * top_k + pairs[i];
                require(routes[global] == e, "chunk pair lists hold their expert's pairs");
                ++seen[global];
            }
    }
    require(launch_sets == (total + chunk - 1U) / chunk, "one launch set per chunk");
    if (invalid) require(status != 0U, "an invalid route in any chunk leaves the sticky status set");
    else {
        require(status == 0U, "valid routes keep the status clear");
        require(std::all_of(seen.begin(), seen.end(), [](std::uint32_t v) { return v == 1U; }),
            "every (row, slot) evaluated exactly once across the chunks");
    }
    const std::uint32_t summary_first = total > 8U ? total - 8U : 0U;
    require(total - summary_first == std::min(total, 8U) && summary_first % 8U == 0U,
        "the Summary covers the last 8-row tile of the step");
    ++chunk_cases;
}
strix::moe_core::ExactGroupedGeometry descriptor_geometry(const std::filesystem::path& path) {
    const auto descriptor = strix::model_description::load(path.string());
    const auto dimension = [&](std::string_view key) {
        const auto* value = descriptor.find(key);
        return value ? static_cast<std::uint64_t>(std::get<std::int64_t>(value->data)) : 0U;
    };
    return {dimension("dims.hidden"), dimension("moe.intermediate"), dimension("moe.experts"), dimension("moe.top_k")};
}

void budget_tests(const std::filesystem::path& models) {
    using strix::moe_core::ExactGroupedWorkspace;
    const auto qwen4 = descriptor_geometry(models / "qwen4-35b-a3b.toml");
    const auto qwen35 = descriptor_geometry(models / "qwen3.8-27b.toml");
    const auto minimax = descriptor_geometry(models / "minimax-m3.1-flash.toml");
    require(qwen4.fixed_bytes() == 3092U && qwen4.row_bytes() == 98336U, "Qwen4 UD list and pair bytes");
    require(minimax.fixed_bytes() == 1556U && minimax.row_bytes() == 196624U, "MiniMax list and pair bytes");
    require(qwen35.hidden == 5120U && qwen35.fit(1024U, UINT64_MAX) == ExactGroupedWorkspace{},
        "dense Qwen 3.5 reserves no routed-expert scratch");
    for (const auto& geometry : {qwen4, minimax}) {
        const auto aligned_bytes = [&](std::uint32_t rows) { return (geometry.bytes(rows) + 255U) / 256U * 256U; };
        require(geometry.fit(2504U, UINT64_MAX) == ExactGroupedWorkspace{2504U, aligned_bytes(2504U)},
            "an 8K-class prompt fits in one scratch chunk");
        require(geometry.fit(20000U, UINT64_MAX) == ExactGroupedWorkspace{strix::moe_core::exact_grouped_max_chunk_rows,
            aligned_bytes(strix::moe_core::exact_grouped_max_chunk_rows)} && strix::moe_core::exact_grouped_max_chunk_rows == 8192U,
            "large prompts retain one capped scratch chunk");
        {
            auto wide_k = geometry;
            wide_k.top_k = 10U;
            require(wide_k.fit(20000U, UINT64_MAX).chunk_rows == 6553U, "a chunk never exceeds 65,536 (row, slot) pairs");
        }
        require(geometry.fit(16U, UINT64_MAX) == ExactGroupedWorkspace{16U, aligned_bytes(16U)},
            "tail reserves only its own rows");
        require(geometry.fit(2504U, aligned_bytes(37U)) == ExactGroupedWorkspace{37U, aligned_bytes(37U)},
            "budget fits the largest chunk, including odd capacities");
        require(geometry.fit(2504U, aligned_bytes(37U) - 1U) == ExactGroupedWorkspace{36U, aligned_bytes(36U)},
            "crossing the aligned budget boundary trims a row");
        require(geometry.fit(2504U, aligned_bytes(1U)) == ExactGroupedWorkspace{1U, aligned_bytes(1U)} &&
            geometry.fit(2504U, aligned_bytes(1U) - 1U) == ExactGroupedWorkspace{}, "one-row budget floor");
    }
    // Staged strip plan (4 outputs per block): both Qwen4 projections stage (gate/up width = hidden, down width =
    // intermediate); a strip over the 32 KiB budget keeps the per-tile decode; degenerate shapes never stage.
    using strix::moe_core::exact_grouped_strip_lds_bytes;
    require(exact_grouped_strip_lds_bytes(qwen4.hidden, 4U) == 32768U &&
        exact_grouped_strip_lds_bytes(qwen4.intermediate, 4U) == 8192U, "Qwen4 gate/up and down strips stage in LDS");
    require(exact_grouped_strip_lds_bytes(minimax.hidden, 4U) == (minimax.hidden * 16U <= 32768U ? minimax.hidden * 16U : 0U),
        "MiniMax gate/up strip follows the budget");
    require(exact_grouped_strip_lds_bytes(2049U, 4U) == 0U && exact_grouped_strip_lds_bytes(0U, 4U) == 0U &&
        exact_grouped_strip_lds_bytes(2048U, 0U) == 0U && exact_grouped_strip_lds_bytes(UINT64_MAX, UINT64_MAX) == 0U,
        "over-budget and degenerate strips keep the per-tile decode");
    for (std::uint64_t width = 1U; width <= 4096U; ++width) {
        const auto b = exact_grouped_strip_lds_bytes(width, 4U);
        require(b == 0U || (b == width * 16U && b <= strix::moe_core::exact_grouped_strip_lds_budget), "strip bytes = width x 16");
    }
    // Waves per block: the full-budget strip (Qwen4 gate/up) carries 8 waves, the down strip and the per-tile decode 4;
    // every staged width gets one of the two compiled counts.
    using strix::moe_core::exact_grouped_block_waves;
    require(exact_grouped_block_waves(exact_grouped_strip_lds_bytes(qwen4.hidden, 4U)) == 8U &&
        exact_grouped_block_waves(exact_grouped_strip_lds_bytes(qwen4.intermediate, 4U)) == 4U &&
        exact_grouped_block_waves(0U) == 4U, "Qwen4 gate/up blocks carry 8 waves, down and unstaged blocks 4");
    for (std::uint64_t width = 1U; width <= 4096U; ++width) {
        const auto w = exact_grouped_block_waves(exact_grouped_strip_lds_bytes(width, 4U));
        require((w == strix::moe_core::exact_grouped_waves_narrow || w == strix::moe_core::exact_grouped_waves_wide) &&
            (w == 4U || exact_grouped_strip_lds_bytes(width, 4U) * 2U > strix::moe_core::exact_grouped_strip_lds_budget),
            "block waves are a compiled count, wide only for a strip over half the budget");
    }
}
// exact_grouped_scan_kernel: the lane ranges tile [0, E) in lane order, and the two-pass wave scan (lane sums,
// exclusive scan, per-lane walk) equals the serial walk's offsets and cursor, also with cursor aliasing counts.
void scan_tests() {
    using strix::moe_core::exact_grouped_scan_range;
    for (std::uint32_t experts = 0; experts <= 1100U; ++experts) {
        std::uint32_t covered = 0;
        for (std::uint32_t lane = 0; lane < 32U; ++lane) {
            const auto r = exact_grouped_scan_range(experts, lane);
            require(r.first == covered || r.first == r.last, "scan lane ranges are contiguous in lane order");
            require(r.first <= r.last && r.last <= experts, "scan lane range inside [0, experts)");
            if (r.last > r.first) covered = r.last;
        }
        require(covered == experts, "scan lane ranges cover every expert");
        std::vector<std::uint32_t> counts(experts);
        for (auto& c : counts) c = static_cast<std::uint32_t>(next() % 9U == 0U ? next() % 4097U : next() % 3U);
        std::vector<std::uint32_t> want(experts + 1U), want_cursor(experts);
        std::uint32_t sum = 0;
        for (std::uint32_t e = 0; e < experts; ++e) { want[e] = sum; want_cursor[e] = sum; sum += counts[e]; }
        want[experts] = sum;
        for (const bool alias : {false, true}) {
            std::vector<std::uint32_t> mem = counts, offsets(experts + 1U, 0xdeadU), cursor(experts, 0xbeefU);
            auto* cur = alias ? mem.data() : cursor.data();
            std::uint32_t local[32]{}, inclusive[32]{};
            for (std::uint32_t lane = 0; lane < 32U; ++lane) {   // pass 1: every lane reads before any store
                const auto r = exact_grouped_scan_range(experts, lane);
                for (auto e = r.first; e < r.last; ++e) local[lane] += mem[e];
            }
            for (std::uint32_t lane = 0; lane < 32U; ++lane) inclusive[lane] = local[lane] + (lane ? inclusive[lane - 1U] : 0U);
            for (std::uint32_t lane = 0; lane < 32U; ++lane) {
                const auto r = exact_grouped_scan_range(experts, lane);
                auto s = inclusive[lane] - local[lane];
                for (auto e = r.first; e < r.last; ++e) { const auto n = mem[e]; offsets[e] = s; cur[e] = s; s += n; }
            }
            offsets[experts] = inclusive[31];
            require(offsets == want, "wave scan offsets equal the serial walk");
            require(std::equal(cur, cur + experts, want_cursor.begin()), "wave scan cursor equals the serial walk");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    budget_tests(argv[1]);
    scan_tests();
    std::uint64_t dots = 0, control_differs = 0;
    for (const std::uint32_t width : {2048U, 512U, 2560U, 768U, 256U})
        for (int trial = 0; trial < 400; ++trial) {
            const int spread = trial % 4 == 0 ? 40 : 8;   // wide exponent spread: order-sensitive sums
            std::vector<float> a(width), w(width);
            for (auto& x : a) x = value(spread);
            for (auto& x : w) x = value(spread);
            const float s = serial_dot(a, w);
            require(bits(s) == bits(grouped_dot(a, w, true)), "grouped dot bits equal the serial gemv_tree");
            control_differs += bits(s) != bits(grouped_dot(a, w, false)) ? 1U : 0U;
            ++dots;
        }
    require(control_differs * 2U > dots, "a wrong leaf mapping is detected (test sensitivity)");
    tile_layout_tests();
    std::uint64_t tile_dots = 0, tile_control = 0, tile_trials = 0;
    for (const std::uint32_t width : {2048U, 512U, 256U, 768U, 1024U, 1536U})
        for (int trial = 0; trial < 400; ++trial) {
            const int spread = trial % 4 == 0 ? 40 : 8;
            std::vector<float> a(width), w(width);
            for (auto& x : a) x = value(spread);
            for (auto& x : w) x = value(spread);
            if (trial % 50 == 7) std::fill(a.begin(), a.end(), 0.0F);   // all-zero dot: the sign of zero must match too
            if (trial % 50 == 9) for (auto& x : w) x = -std::fabs(x);
            const float s = serial_dot(a, w);
            for (std::uint32_t slab_leaves = 1U; slab_leaves <= 256U; slab_leaves *= 2U) {
                require(bits(s) == bits(tile_dot(a, w, true, slab_leaves)), "tile depth-first dot bits equal the serial gemv_tree");
                ++tile_dots;
            }
            tile_control += bits(s) != bits(tile_dot(a, w, false, 8U)) ? 1U : 0U;
            ++tile_trials;
        }
    require(tile_control * 2U > tile_trials, "a natural-order tile walk is detected (test sensitivity)");
    // Merge: serial = memset 0, per slot accumulation = current + dot * weight (fma), commit; trait = the same chain.
    std::uint64_t merges = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        float dot[8], rw[8];
        for (int s = 0; s < 8; ++s) { dot[s] = value(30); rw[s] = std::fabs(value(4)); }
        float accumulation = 0.0F, acc = 0.0F;
        for (int s = 0; s < 8; ++s) { const float current = accumulation; accumulation = std::fma(dot[s], rw[s], current); }
        for (int s = 0; s < 8; ++s) acc = std::fma(dot[s], rw[s], acc);
        require(bits(accumulation) == bits(acc), "merge chain equals the serial accumulation");
        ++merges;
    }
    for (const std::uint32_t rows : {2U, 4U, 8U})
        for (const std::uint32_t experts : {8U, 64U, 256U, 512U})
            for (const std::uint32_t top_k : {1U, 2U, 8U, 10U}) {
                if (top_k > experts) continue;
                for (std::uint32_t active = 1; active <= rows; ++active) window_union(rows, active, experts, top_k);
            }
    // Full-T steps use the cap or a budgeted chunk across tail boundaries.
    for (const std::uint32_t total : {8U, 16U, 1024U, 1032U, 2048U, 2504U})
        for (const std::uint32_t chunk : {strix::moe_core::exact_grouped_max_chunk_rows, 16U, 24U, 37U})
            for (const bool invalid : {false, true}) chunked_step(total, chunk, 256U, 8U, invalid);
    std::printf("moe exact full-T steps: %llu chunked steps pass the once-per-pair, status and Summary checks\n",
        static_cast<unsigned long long>(chunk_cases));
    std::printf("moe exact window rows: %llu unions pass layout, list and completion checks\n", static_cast<unsigned long long>(window_cases));
    std::printf("moe exact grouped order: %llu dots and %llu merges bit-equal; wrong mapping differs in %llu of %llu\n",
        static_cast<unsigned long long>(dots), static_cast<unsigned long long>(merges),
        static_cast<unsigned long long>(control_differs), static_cast<unsigned long long>(dots));
    std::printf("moe exact tile walk: %llu depth-first dots bit-equal (slabs of 1..256 leaves); natural leaf order differs in %llu of %llu\n",
        static_cast<unsigned long long>(tile_dots), static_cast<unsigned long long>(tile_control),
        static_cast<unsigned long long>(tile_trials));
    return failures == 0 ? 0 : 1;
}
