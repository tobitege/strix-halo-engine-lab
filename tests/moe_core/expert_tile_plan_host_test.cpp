// expert_tile_plan::build_host vs a brute-force reference.
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/expert_tile_plan.hpp"
#include "moe_core/expert_small_m.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

namespace etp = strix::moe_core::expert_tile_plan;

namespace {

// Brute force: stable sort assignments by expert, pad each expert to the tile.
void reference(const std::vector<int>& ids, unsigned experts, etp::Plan p, std::vector<unsigned>& tiles,
               std::vector<unsigned>& sorted) {
    tiles.assign(etp::tiles_len(p), 0u);
    for (unsigned t = 0; t < p.max_ctas; ++t) tiles[t] = etp::kEmpty;
    sorted.assign(p.rows, etp::kEmpty);
    unsigned row = 0u;
    unsigned live = 0u;
    for (unsigned e = 0; e < experts; ++e) {
        std::vector<unsigned> mine;
        for (size_t a = 0; a < ids.size(); ++a)
            if (ids[a] == static_cast<int>(e)) mine.push_back(static_cast<unsigned>(a));
        for (size_t i = 0; i < mine.size(); ++i) {
            if (i % p.tile == 0u) {
                tiles[live] = e;
                ++live;
            }
            sorted[row + i] = mine[i];
            tiles[p.max_ctas + live - 1u] = row + static_cast<unsigned>(i) + 1u;
        }
        row += static_cast<unsigned>((mine.size() + p.tile - 1u) / p.tile) * p.tile;
    }
    tiles[2u * p.max_ctas] = live;
}

// Reference tile selection by token count, for at most 4096 tokens.
unsigned reference_tile(unsigned tokens) {
    return tokens <= 8u ? 8u : tokens <= 128u ? 16u : tokens <= 384u ? 32u : tokens <= 768u ? 64u : tokens <= 4096u ? 128u : 256u;
}

// Plan tiles = expert weight passes (each live tile streams one expert's N x K weights once per N block).
unsigned weight_passes(const std::vector<int>& ids, unsigned experts, unsigned tile) {
    unsigned tiles = 0u;
    for (unsigned e = 0; e < experts; ++e) {
        unsigned c = 0u;
        for (int id : ids) c += id == static_cast<int>(e) ? 1u : 0u;
        tiles += (c + tile - 1u) / tile;
    }
    return tiles;
}

// Exercise producer counts on the real expert plan, with arbitrary CTA arrival order and no padding producers.
bool fused_schedule(unsigned rows, unsigned experts, unsigned outputs_per_tile, std::mt19937& rng) {
    namespace sm = strix::moe_core::expert_small_m;
    constexpr unsigned top_k = 8U, hidden = 2304U, intermediate = 1152U;
    const auto l = sm::layout(rows, top_k, experts, hidden, intermediate, true);
    const auto base = sm::layout(rows, top_k, experts, hidden, intermediate);
    if (l.arrivals != base.bytes || l.image != base.image || l.bytes > sm::bytes(64U, top_k, experts, hidden, intermediate, true))
        return false;
    std::vector<int> ids(rows * top_k);
    for (unsigned token = 0U; token < rows; ++token)
        for (unsigned k = 0U; k < top_k; ++k)
            ids[token * top_k + k] = static_cast<int>((token * 7U + k) % experts);
    std::vector<unsigned> plan(etp::tiles_len(l.plan)), sorted(l.plan.rows);
    etp::build_host(ids.data(), rows, top_k, experts, l.plan, plan.data(), sorted.data());
    const unsigned panels = hidden / outputs_per_tile;
    std::vector<unsigned> arrivals(rows * panels), expected_last(rows * panels);
    std::vector<unsigned> producers;
    for (unsigned tile = 0U; tile < plan[2U * l.plan.max_ctas]; ++tile)
        for (unsigned s = tile * l.plan.tile; s < plan[l.plan.max_ctas + tile]; ++s) {
            if (sorted[s] >= ids.size()) return false;
            for (unsigned panel = 0U; panel < panels; ++panel)
                producers.push_back(sm::down_arrival(sorted[s] / top_k, panel, panels));
        }
    std::shuffle(producers.begin(), producers.end(), rng);
    for (const unsigned i : producers) {
        if (i >= arrivals.size()) return false;
        if (sm::last_down_arrival(arrivals[i]++, top_k)) ++expected_last[i];
    }
    return std::ranges::all_of(arrivals, [](unsigned n) { return n == top_k; }) &&
           std::ranges::all_of(expected_last, [](unsigned n) { return n == 1U; });
}

bool paired_channels() {
    namespace sm = strix::moe_core::expert_small_m;
    constexpr unsigned width = 1152U;
    std::vector<bool> seen(2U * width);
    for (unsigned output = 0U; output < 2U * width; output += 64U)
        for (unsigned lane = 0U; lane < 32U; ++lane) {
            const auto g = sm::paired_gate_channel(output + lane, width);
            const auto u = sm::paired_gate_channel(output + lane + 32U, width);
            if (g != output / 2U + lane || u != g + width || seen[g] || seen[u]) return false;
            seen[g] = seen[u] = true;
        }
    return std::ranges::all_of(seen, [](bool hit) { return hit; });
}

}  // namespace

int main() {
    std::mt19937 rng(1203u);
    const unsigned top_k = 8u;
    int failures = 0;
    int cases = 0;
    for (unsigned experts : {128u, 256u}) {
        for (unsigned rows : {1u, 2u, 4u, 8u, 16u, 64u, 512u}) {
            for (int variant = 0; variant < 3; ++variant) {
                // variant 0: uniform; 1: skewed to few experts (duplicates); 2: one expert
                std::vector<int> ids(rows * top_k);
                std::uniform_int_distribution<unsigned> any(0u, experts - 1u);
                std::uniform_int_distribution<unsigned> few(0u, 3u);
                for (auto& id : ids)
                    id = static_cast<int>(variant == 0 ? any(rng) : (variant == 1 ? few(rng) * 7u : 5u));
                unsigned max_count = 0u;
                for (unsigned e = 0; e < experts; ++e) {
                    unsigned c = 0u;
                    for (int id : ids) c += id == static_cast<int>(e) ? 1u : 0u;
                    if (c > max_count) max_count = c;
                }
                // moeport D item a (wave4/merge/moeport-DIFFS.md): the max-rows tile never takes more weight passes (CTAs per
                // N block) than the reference token-count tile.
                if (weight_passes(ids, experts, etp::tile_rows(max_count)) > weight_passes(ids, experts, reference_tile(rows))) {
                    ++failures;
                    std::printf("FAIL passes experts=%u rows=%u variant=%d\n", experts, rows, variant);
                }
                for (unsigned tile : {16u, 64u, 128u, etp::tile_rows(max_count)}) {
                    const etp::Plan p = etp::plan_for(rows, top_k, experts, tile);
                    std::vector<unsigned> tiles(etp::tiles_len(p), 0x5a5a5a5au);
                    std::vector<unsigned> sorted(p.rows, 0x5a5a5a5au);
                    etp::build_host(ids.data(), rows, top_k, experts, p, tiles.data(), sorted.data());
                    std::vector<unsigned> rt;
                    std::vector<unsigned> rs;
                    reference(ids, experts, p, rt, rs);
                    ++cases;
                    if (tiles != rt || sorted != rs || p.rows != p.max_ctas * tile) {
                        ++failures;
                        std::printf("FAIL experts=%u rows=%u variant=%d tile=%u\n", experts, rows, variant, tile);
                    }
                }
            }
        }
    }
    static_assert(etp::tile_rows(1u) == 16u && etp::tile_rows(16u) == 16u && etp::tile_rows(17u) == 64u &&
                      etp::tile_rows(64u) == 64u && etp::tile_rows(65u) == 128u,
                  "tile table");
    static_assert(etp::routed_tile_rows(64u, 8u, 128u) == 16u && etp::routed_tile_rows(1u, 8u, 128u) == 16u &&
                      etp::routed_tile_rows(64u, 2u, 4u) == 64u && etp::routed_tile_rows(32u, 2u, 4u) == 16u &&
                      etp::routed_tile_rows(200u, 8u, 16u) == 128u,
                  "routed tile: 16 rows at a routed mean <= 16, else the bound table");
    // The small-M reservation covers every launch of up to max_rows rows (a shorter launch may take more 16-row tiles).
    namespace sm = strix::moe_core::expert_small_m;
    for (const auto& [k, e] :
         {std::pair{8u, 128u}, std::pair{2u, 4u}, std::pair{8u, 32u}, std::pair{4u, 16u}, std::pair{1u, 1u}}) {
        for (unsigned max_rows = 1u; max_rows <= 64u; ++max_rows) {
            const auto reserved = sm::bytes(max_rows, k, e, 2304u, 1152u);
            for (unsigned r = 1u; r <= max_rows; ++r) {
                ++cases;
                if (sm::layout(r, k, e, 2304u, 1152u).bytes > reserved) {
                    if (failures < 8)
                        std::printf("FAIL small-m reservation top_k=%u experts=%u max=%u rows=%u\n", k, e,
                                    max_rows, r);
                    ++failures;
                }
            }
        }
    }
    for (const unsigned r : {1U, 8U, 64U})
        for (const unsigned e : {16U, 128U})
            for (const unsigned panel : {32U, 64U}) {
                ++cases;
                if (!fused_schedule(r, e, panel, rng)) {
                    ++failures;
                    std::printf("FAIL fused schedule rows=%u experts=%u panel=%u\n", r, e, panel);
                }
            }
    ++cases;
    if (!paired_channels()) {
        ++failures;
        std::puts("FAIL paired gate/up channels");
    }
    namespace gemm = strix::moe_core::expert_gemm;
    namespace lp = strix::lowprec;
    constexpr auto caps = lp::capabilities(lp::Device::sm_120);
    using enum gemm::Tier;
    using enum gemm::ExpertWeights;
    for (const auto w : {nvfp4, mxfp8}) {
        ++cases;
        if (gemm::select(w, caps, 64U, turbo, gemm::Override::fused) != gemm::Body::grouped_fused ||
            gemm::select(w, caps, 64U, exact, gemm::Override::fused) != gemm::Body::incumbent ||
            gemm::select(w, caps, 64U, fast, gemm::Override::fused) != gemm::select(w, caps, 64U, fast) ||
            gemm::select(w, caps, 64U, turbo) == gemm::Body::grouped_fused ||
            gemm::select(w, caps, 65U, turbo, gemm::Override::fused) == gemm::Body::grouped_fused) {
            ++failures;
            std::puts("FAIL fused tier admission");
        }
    }
    std::printf("expert_tile_plan: %d cases, %d failures\n", cases, failures);
    return failures == 0 ? 0 : 1;
}
