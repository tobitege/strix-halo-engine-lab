// HIP grouped decode adapter: the shared expert_tile_plan, converted to the
// incumbent compact tables, equals build_compact's tables word for word at the
// incumbent tile heights (16/32/48 and whole-expert-sized). Identical tables =>
// the projection bodies read the same operands in the same order (bit-exact).
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/hip_expert_tile_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace etp = strix::moe_core::expert_tile_plan;
namespace het = strix::moe_core::hip_expert_tiles;

namespace {

struct Compact {
    unsigned count = 0U;
    std::vector<unsigned> experts, begins, rows, slots;
};

// Host replica of expert_batch_decode::build_compact (local_slots = false): experts
// ascending, each expert's assignments in slot order, split every `height`.
Compact incumbent(const std::vector<unsigned>& ids, const std::vector<unsigned>* status, unsigned top_k,
                  unsigned experts, unsigned height) {
    Compact c;
    const auto a_n = static_cast<unsigned>(ids.size());
    unsigned pairs = 0U;
    for (unsigned e = 0; e < experts; ++e) {
        std::vector<unsigned> mine;
        for (unsigned a = 0; a < a_n; ++a) {
            const bool live = !status || (*status)[a / top_k] == 0U;
            if (live && ids[a] == e) mine.push_back(a);
        }
        for (unsigned i = 0; i < mine.size(); ++i) {
            if (i % height == 0U) {
                c.experts.push_back(e);
                c.begins.push_back(pairs + i);
            }
            c.rows.push_back(mine[i] / top_k);
            c.slots.push_back(mine[i]);
        }
        pairs += static_cast<unsigned>(mine.size());
    }
    c.count = static_cast<unsigned>(c.experts.size());
    c.begins.push_back(pairs);
    return c;
}

Compact adapted(const std::vector<unsigned>& ids, const std::vector<unsigned>* status, unsigned rows,
                unsigned top_k, unsigned experts, unsigned height, bool& shared_equal) {
    const auto p = etp::plan_for(rows, top_k, experts, height);
    std::vector<unsigned> tiles(etp::tiles_len(p)), sorted(p.rows);
    het::build_host(ids.data(), status ? status->data() : nullptr, rows, top_k, experts, p, tiles.data(),
                    sorted.data());
    shared_equal = true;
    if (!status) {  // Same layout as the shared plan builder itself.
        std::vector<int> sids(ids.begin(), ids.end());
        std::vector<unsigned> t2(etp::tiles_len(p)), s2(p.rows);
        etp::build_host(sids.data(), rows, top_k, experts, p, t2.data(), s2.data());
        shared_equal = t2 == tiles && s2 == sorted;
    }
    const unsigned live = tiles[2U * p.max_ctas];
    Compact c;
    c.experts.resize(live);
    c.begins.resize(live + 1U);
    unsigned total = 0U;
    for (unsigned t = 0; t < live; ++t) total += het::tile_count(p, tiles.data(), t);
    c.rows.resize(total);
    c.slots.resize(total);
    het::to_compact_host(p, tiles.data(), sorted.data(), top_k, &c.count, c.experts.data(), c.begins.data(),
                         c.rows.data(), c.slots.data());
    return c;
}

}  // namespace

int main() {
    std::mt19937 rng(1151U);
    unsigned cases = 0U, failures = 0U;
    for (const unsigned experts : {8U, 64U, 128U, 256U}) {
        for (const unsigned top_k : {1U, 4U, 8U}) {
            if (top_k > experts) continue;
            for (const unsigned rows : {1U, 2U, 4U, 8U, 16U, 17U, 33U, 64U}) {
                for (const unsigned height : {16U, 32U, 48U, rows * top_k}) {
                    for (unsigned trial = 0; trial < 4U; ++trial) {
                        // Distinct ids per row (router contract); trial 3 skews to few experts.
                        std::vector<unsigned> ids(rows * top_k);
                        const unsigned span = trial == 3U ? (top_k > 4U ? top_k : 4U) : experts;
                        for (unsigned r = 0; r < rows; ++r) {
                            std::vector<unsigned> pool(span < experts ? span : experts);
                            for (unsigned i = 0; i < pool.size(); ++i) pool[i] = i;
                            std::shuffle(pool.begin(), pool.end(), rng);
                            for (unsigned k = 0; k < top_k; ++k) ids[r * top_k + k] = pool[k];
                        }
                        std::vector<unsigned> status(rows, 0U);
                        if (trial == 2U) status[rows / 2U] = 1U;
                        const auto* st = trial == 2U ? &status : nullptr;
                        bool shared_equal = false;
                        const auto want = incumbent(ids, st, top_k, experts, height);
                        const auto got = adapted(ids, st, rows, top_k, experts, height, shared_equal);
                        const bool ok = shared_equal && want.count == got.count && want.experts == got.experts &&
                                        want.begins == got.begins && want.rows == got.rows &&
                                        want.slots == got.slots &&
                                        got.count <= etp::plan_for(rows, top_k, experts, height).max_ctas;
                        ++cases;
                        if (!ok) {
                            ++failures;
                            std::printf("FAIL E=%u K=%u rows=%u h=%u trial=%u\n", experts, top_k, rows, height,
                                        trial);
                        }
                    }
                }
            }
        }
    }
    std::printf("hip expert tile plan: %u cases, %u failures\n", cases, failures);
    return failures == 0U ? 0 : 1;
}
