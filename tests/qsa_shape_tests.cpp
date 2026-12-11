// HIP QSA compiled geometry (strix/qsa_shape.hpp) against the generated model_data headers: every model that used the
// path before keeps its admission under the descriptor-derived predicates, and the literal forms they replaced decide
// the same way on the probes. Newly admitted shapes are listed explicitly (each has its own GPU cell).
#include <cstdint>
#include <cstdio>
#include <string_view>

#include "strix/qsa_shape.hpp"

namespace {
namespace q = strix::qsa_shape;
int failures = 0;
void expect(bool ok, const char* what, std::string_view model) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (%.*s)\n", what, static_cast<int>(model.size()), model.data());
        ++failures;
    }
}
// The literal forms the predicates replaced (launcher grouped/hierarchical gates, pooled score / committed pool,
// indexer projection WMMA layout).
bool old_grouped(std::uint32_t d, std::uint32_t heads, std::uint32_t layers, std::uint32_t budget, std::uint32_t ratio) {
    return d == 256U && heads <= 64U && layers <= 48U && budget == 2048U && ratio == 4U;
}
bool new_grouped(std::uint32_t d, std::uint32_t heads, std::uint32_t layers, std::uint32_t budget, std::uint32_t ratio) {
    return d == q::kHeadDim && heads <= 64U && layers <= q::kMaxLayers && q::selection_compiled(budget, ratio);
}
bool old_index(std::uint32_t heads, std::uint32_t dim) { return heads == 4U && dim == 128U; }
bool old_wmma(std::uint32_t hidden, std::uint32_t count, std::uint32_t e0, std::uint32_t e1) {
    return hidden == 2560U && ((count == 1U && e0 == 128U) || (count == 2U && e0 == 512U && e1 == 640U));
}
} // namespace

int main() {
    static_assert(q::kHeadDim == 256U && q::kIndexHeads == 4U && q::kIndexHeadDim == 128U && q::kIndexKvHeads == 1U);
    static_assert(q::kBudget == 2048U && q::kCompressRatio == 4U && q::kMaxLayers == 48U && q::kPoolEntryBytes == 256U);
    static_assert(sizeof(q::kDescribed) / sizeof(q::kDescribed[0]) == 2U);
    unsigned newly_admitted = 0U;
    for (const auto& s : q::kDescribed) {
        expect(old_grouped(s.head_dim, s.heads, s.layers, s.budget, s.compress_ratio) ==
                   new_grouped(s.head_dim, s.heads, s.layers, s.budget, s.compress_ratio), "grouped/hierarchical admission", s.name);
        expect(old_index(s.index_heads, s.index_head_dim) == q::index_compiled(s.index_heads, s.index_head_dim),
            "pooled indexer admission", s.name);
        const auto qw = s.index_q_width(), kw = s.index_k_width();
        for (const unsigned count : {1U, 2U}) {
            const auto e0 = count == 1U ? kw : qw, e1 = count == 1U ? 0U : qw + kw;
            const bool before = old_wmma(s.hidden, count, e0, e1), after = q::index_wmma_geometry(s.hidden, count, e0, e1);
            expect(after, "indexer WMMA admits the described q/k roles", s.name);
            if (before) expect(after, "indexer WMMA keeps a previously admitted shape", s.name);
            if (!before && after) {
                ++newly_admitted;
                std::printf("NEWLY_ADMITTED index_proj_wmma model=%.*s hidden=%u segments=%u ends=%u,%u\n",
                    static_cast<int>(s.name.size()), s.name.data(), s.hidden, count, e0, e1);
            }
        }
        std::printf("QSA_SHAPE model=%.*s hidden=%u layers=%u heads=%u/%u D=%u index=%ux%u(kv %u) budget=%u ratio=%u\n",
            static_cast<int>(s.name.size()), s.name.data(), s.hidden, s.layers, s.heads, s.kv_heads, s.head_dim,
            s.index_heads, s.index_head_dim, s.index_kv_heads, s.budget, s.compress_ratio);
    }
    // Probes outside the described set decline exactly as the literal forms did.
    struct G { std::uint32_t d, heads, layers, budget, ratio; };
    for (const G g : {G{128U, 24U, 48U, 2048U, 4U}, G{256U, 65U, 48U, 2048U, 4U}, G{256U, 24U, 49U, 2048U, 4U},
                      G{256U, 24U, 48U, 1024U, 4U}, G{256U, 24U, 48U, 2048U, 8U}, G{256U, 64U, 48U, 2048U, 4U}})
        expect(old_grouped(g.d, g.heads, g.layers, g.budget, g.ratio) == new_grouped(g.d, g.heads, g.layers, g.budget, g.ratio),
            "grouped probe", "probe");
    for (const auto hidden : {2304U, 2558U, 4096U})
        expect(!q::index_wmma_geometry(hidden, 2U, 512U, 640U), "WMMA probe hidden outside the described set", "probe");
    expect(!q::index_wmma_geometry(2560U, 2U, 256U, 384U), "WMMA probe query width", "probe");
    expect(!q::index_wmma_geometry(2560U, 1U, 64U, 0U), "WMMA probe key width", "probe");
    expect(!q::index_wmma_geometry(2560U, 3U, 512U, 640U), "WMMA probe segment count", "probe");
    expect(!q::index_compiled(32U, 128U) && !q::index_compiled(4U, 64U), "pooled indexer probes", "probe");
    expect(newly_admitted == 2U, "only Qwen4 index_proj_wmma (key-only and query+key) is newly admitted", "Qwen4");
    if (failures) return 1;
    std::printf("qsa_shape_tests OK (%u newly admitted forms)\n", newly_admitted);
    return 0;
}
