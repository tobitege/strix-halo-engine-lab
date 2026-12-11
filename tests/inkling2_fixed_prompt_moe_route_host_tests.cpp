// Host fixture (rf_candet7): the MoE form of one PROMPT row under the HIP fixed identity
// (STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE=1, ResidentDensePolicy::hip_fixed_wmma) for every container a C8 served run can
// put it in: a prefill chunk of any height (the prompt piece / grouped-prompt pass heights follow scheduler timing) or a
// mixed decode / verify pass. The route is replayed through the production selector (mini_integer_chunk_route ->
// mini_resident_chunk_route). Negative control: the incumbent sends the same row to packed R1 in a one-row chunk and to
// the grouped prefill tile in a taller one (two arithmetics, so the row's bits followed the piece height). Fixed: one
// form (packed R1, whose row bits equal a one-row launch at any height) for every container. Default routes unchanged.
#include "inkling2/inkling2_mini_integer_policy.hpp"
#include "inkling2/inkling2_mini_resident_route.hpp"

#include <cstdio>
#include <set>

namespace {

namespace mini = strix::inkling2;
using mini::MiniAppendKind;

constexpr unsigned kMaxChunkRows = 4096U;

// 0 = packed R1 rows, 1 = grouped prefill tile.
unsigned prompt_form(MiniAppendKind kind, unsigned rows, bool fixed) {
    const auto route = mini::mini_integer_chunk_route(kind, rows, /*packed_decode=*/true, /*w4a4=*/false,
                                                      /*cohort_rows=*/true, /*grouped_prefill=*/false,
                                                      /*integer_moe=*/false, fixed);
    return route.packed_moe ? 0U : 1U;
}

std::set<unsigned> forms(bool fixed) {
    std::set<unsigned> seen;
    for (unsigned rows = 1U; rows <= kMaxChunkRows; ++rows) seen.insert(prompt_form(MiniAppendKind::prefill, rows, fixed));
    for (unsigned rows = 1U; rows <= mini::kMiniWideVerifyRows; ++rows)
        seen.insert(prompt_form(MiniAppendKind::verify, rows, fixed));
    for (unsigned rows = 1U; rows <= 64U; ++rows) seen.insert(prompt_form(MiniAppendKind::decode, rows, fixed));
    return seen;
}

bool default_unchanged() {
    for (const auto kind : {MiniAppendKind::prefill, MiniAppendKind::decode, MiniAppendKind::verify})
        for (bool packed : {false, true})
            for (bool w4a4 : {false, true})
                for (bool cohort : {false, true})
                    for (bool grouped : {false, true})
                        for (unsigned rows = 1U; rows <= 300U; ++rows) {
                            const auto off = mini::mini_resident_chunk_route(kind, rows, packed, w4a4, cohort, grouped);
                            const auto old = mini::mini_resident_route(
                                kind, rows, packed && !(mini::mini_w4a4_rows(w4a4, kind) ||
                                                        (grouped && kind == MiniAppendKind::prefill)),
                                false, cohort);
                            const auto on = mini::mini_resident_chunk_route(kind, rows, packed, w4a4, cohort, grouped, true);
                            if (off.attention_rows != old.attention_rows || off.packed_moe != old.packed_moe ||
                                off.step_graph != old.step_graph)
                                return false;
                            // The identity changes prefill rows only, and only with packed cohort rows and no
                            // grouped / W4A4 prompt rule; attention rows and step graphs never change.
                            const bool bound = kind == MiniAppendKind::prefill && packed && cohort && !w4a4 && !grouped;
                            if (on.attention_rows != old.attention_rows || on.step_graph != old.step_graph ||
                                on.packed_moe != (bound ? true : old.packed_moe))
                                return false;
                        }
    return true;
}

}  // namespace

int main() {
    const auto incumbent = forms(false);
    const auto fixed = forms(true);
    if (incumbent.size() < 2U) {
        std::printf("FAIL negative control: the incumbent prompt-row MoE form does not depend on the container\n");
        return 1;
    }
    if (fixed.size() != 1U || *fixed.begin() != 0U) {
        std::printf("FAIL fixed identity: %zu prompt-row MoE forms\n", fixed.size());
        return 1;
    }
    if (!default_unchanged()) {
        std::printf("FAIL default / gated routes changed\n");
        return 1;
    }
    std::printf("PASS fixed-prompt-moe-route/v1: prompt row in prefill chunks 1..%u + verify 1..%u + decode 1..64 -> "
                "1 form (packed R1); incumbent %zu forms (R1 at 1 row, grouped tile above)\n",
                kMaxChunkRows, mini::kMiniWideVerifyRows, incumbent.size());
    return 0;
}
