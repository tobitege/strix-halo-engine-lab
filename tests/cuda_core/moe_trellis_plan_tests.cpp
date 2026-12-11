// Trellis MoE host plan digest (no CUDA runtime). The digest covers what moe_trellis.cu derives on the host
// for the shapes its callers bind today (GLM routed / shared / dense, from the model descriptor): admission,
// routes, entries, group counts, the row-path expert count, the one-CTA kernel block, the per-group event
// count and every workspace buffer offset. A change that keeps the digest keeps those launches and layouts.
#include "cuda/core/moe_group_schedule.hpp"
#include "cuda/core/moe_trellis_plan.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
namespace t = strix::cuda::core::trellis_ops;
namespace glm = strix::model_data::glm_5_3_flash;
using strix::model::narrow;

struct Digest {
    std::uint64_t x = 0xcbf29ce484222325ULL;
    void add(std::uint64_t v) {
        for (int b = 0; b < 8; ++b) x = (x ^ ((v >> (8 * b)) & 0xffU)) * 0x100000001b3ULL;
    }
};

void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}

constexpr unsigned hidden = narrow<unsigned>(glm::dims::hidden);
constexpr unsigned routed_inter = narrow<unsigned>(glm::moe::intermediate);
constexpr unsigned dense_inter = narrow<unsigned>(glm::dims::intermediate);
constexpr unsigned routed_experts = narrow<unsigned>(glm::moe::experts);

constexpr unsigned routed_top_k = narrow<unsigned>(glm::moe::top_k);
namespace mm = strix::model_data::minimax_m3_1_flash;
namespace ds = strix::model_data::deepseek_v4_1_flash;

void add_layout(Digest& d, unsigned rows, unsigned e, unsigned h, unsigned i, unsigned routes, bool c1) {
    const std::uintptr_t base = std::uintptr_t{1} << 40;
    const t::plan::Layout l(reinterpret_cast<void*>(base), rows, e, h, i, routes, c1);
    auto off = [&](const void* p) { return p ? std::uint64_t(reinterpret_cast<std::uintptr_t>(p) - base) : ~0ULL; };
    for (const void* p : {(const void*)l.counts, (const void*)l.offsets, (const void*)l.cursor, (const void*)l.map,
                          (const void*)l.tiles, (const void*)l.counter, (const void*)l.qg, (const void*)l.qu,
                          (const void*)l.qd, (const void*)l.ag, (const void*)l.au, (const void*)l.ad,
                          (const void*)l.activation, (const void*)l.contribution})
        d.add(off(p));
    if (c1)
        for (const void* p : {(const void*)l.qg2, (const void*)l.qu2, (const void*)l.qd2, (const void*)l.scratch_g,
                              (const void*)l.scratch_u, (const void*)l.problems})
            d.add(off(p));
    d.add(l.size);
}

struct Shape { unsigned e, k, h, i; };

std::uint64_t plan_digest(std::initializer_list<Shape> shapes) {
    Digest d;
    d.add(t::group_size);
    d.add(t::expert_capacity);  // one-CTA prefix_par / compact_active block and shared arrays
    d.add(t::event_groups);     // Profile / CutlassExecution per-group events
    for (const Shape s : shapes) {
        for (unsigned rows : {1U, 2U, 3U, 4U, 5U, 16U, 32U, 64U, 2048U, 2049U, 8192U}) {
            const bool ok = t::plan::admits(rows, s.e, s.h, s.i, s.k);
            d.add(ok);
            if (!ok) continue;
            const unsigned routes = s.k;  // the launch's routes: Call::top_k
            d.add(routes);
            d.add(std::uint64_t{rows} * routes);                                // entries
            d.add(t::c1_groups(s.e, rows, routes, false));                      // grouped launches
            d.add(t::c1_groups(s.e, rows, routes, true));                       // compacted grouped launches
            d.add(s.e < rows * routes ? s.e : rows * routes);                   // row-path expert count
            for (bool c1 : {false, true}) add_layout(d, rows, s.e, s.h, s.i, routes, c1);
        }
    }
    return d.x;
}

// Digest of the bound GLM plan (routed, shared, dense) at fc3fa04233 + the verbatim plan extraction, before
// the descriptor-driven top_k / capacity: the GLM plan must not move.
constexpr std::uint64_t kBoundDigest = 0x42887cb87b76228aULL;
// Newly admitted geometry: MiniMax moe.experts / moe.top_k (E128, K4) with its expert H / I.
constexpr std::uint64_t kMiniMaxDigest = 0x764543e5a4d7ed7aULL;
}  // namespace

int main() {
    const auto digest = plan_digest({Shape{routed_experts, routed_top_k, hidden, routed_inter},
                                     Shape{1, 1, hidden, routed_inter}, Shape{1, 1, hidden, dense_inter}});
    std::printf("trellis bound plan digest 0x%016llx\n", static_cast<unsigned long long>(digest));
    need(digest == kBoundDigest, "bound GLM trellis plan digest unchanged");

    const Shape minimax{narrow<unsigned>(mm::moe::experts), narrow<unsigned>(mm::moe::top_k),
                        narrow<unsigned>(mm::dims::hidden), narrow<unsigned>(mm::moe::intermediate)};
    const auto mm_digest = plan_digest({minimax});
    std::printf("trellis minimax plan digest 0x%016llx\n", static_cast<unsigned long long>(mm_digest));
    need(mm_digest == kMiniMaxDigest, "minimax E/K trellis plan digest");

    // Top-k is honored, never read as the GLM value: map / activations / contributions scale with it.
    const t::plan::Layout k4(nullptr, 1, minimax.e, minimax.h, minimax.i, minimax.k, true);
    const t::plan::Layout k8(nullptr, 1, minimax.e, minimax.h, minimax.i, routed_top_k, true);
    need(minimax.k != routed_top_k && k4.size < k8.size, "workspace follows the call's top_k");
    // Admission (plan::admits, shared by workspace_bytes* and enqueue*).
    need(t::plan::admits(1, routed_experts, hidden, routed_inter, routed_top_k), "GLM routed admitted");
    need(t::plan::admits(1, minimax.e, minimax.h, minimax.i, minimax.k), "MiniMax E/K admitted");
    need(!t::plan::admits(1, routed_experts, hidden, routed_inter, 0), "top_k 0 refused");
    need(!t::plan::admits(1, minimax.e, minimax.h, minimax.i, minimax.e + 1), "top_k > experts refused");
    need(!t::plan::admits(1, 1, hidden, routed_inter, routed_top_k), "one expert with top_k != 1 refused");
    need(t::plan::admits(1, 1, hidden, routed_inter, 1), "one expert, one route admitted");
    const unsigned ds_experts = narrow<unsigned>(ds::moe::n_routed_experts);
    need((ds_experts > t::expert_capacity) ==
             !t::plan::admits(1, ds_experts, hidden, routed_inter, narrow<unsigned>(ds::moe::num_experts_per_tok)),
         "experts above the bound capacity refused");
    need(t::event_groups * t::group_size >= t::expert_capacity &&
             (t::event_groups - 1) * t::group_size < t::expert_capacity,
         "one event set per expert group of the capacity");
    std::puts("moe_trellis_plan_tests: ok");
    return 0;
}
