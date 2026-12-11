// The plan of the tagged-ring block attention (strix/attn/tagged_block_plan.hpp) against the declared rule written out by
// brute force: block row r at anchor P sees ring keys P + r - window < j < P and every block row; the chunks start at an
// absolute multiple of the chunk at or below row 0's first visible key and cover through the last block row.

#include "strix/attn/tagged_block_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;
void check(bool ok, const char* what, std::uint64_t anchor) {
    if (!ok) {
        ++failures;
        if (failures < 20) std::fprintf(stderr, "FAIL %s at anchor %llu\n", what, static_cast<unsigned long long>(anchor));
    }
}

template <class P>
unsigned run(std::uint64_t from, std::uint64_t to) {
    unsigned widest = 0;
    for (std::uint64_t anchor = from; anchor < to; ++anchor) {
        for (unsigned row = 0; row < P::kBlock; ++row) {
            const std::uint64_t lo = anchor >= P::kWindow + 8U ? anchor - P::kWindow - 8U : 0U;
            for (std::uint64_t key = lo; key < anchor + P::kBlock + 4U; ++key) {
                const bool declared = key < anchor ? key + P::kWindow > anchor + row : key < anchor + P::kBlock;
                check(P::visible(anchor, row, key) == declared, "visibility", anchor);
            }
            check(P::first(anchor, row) >= P::first(anchor, 0U), "row 0 has the lowest left edge", anchor);
        }
        const auto first = P::first(anchor, 0U), base = P::base(anchor);
        const auto chunks = P::chunks(anchor);
        check(base % P::kChunk == 0U && base <= first && first < base + P::kChunk, "absolute first chunk", anchor);
        check(base + std::uint64_t{chunks} * P::kChunk >= anchor + P::kBlock, "chunks cover the block", anchor);
        check(chunks > 0U && base + std::uint64_t{chunks - 1U} * P::kChunk < anchor + P::kBlock, "no empty last chunk", anchor);
        check(chunks <= P::max_chunks(), "scratch bound", anchor);
        if (chunks > widest) widest = chunks;
    }
    return widest;
}

}  // namespace

int main() {
    using G = strix::attn::tagged_block::Plan<1024U, 8U, 64U>;  // the bound g4-dflash-v1.1 geometry
    static_assert(G::max_chunks() == 18U, "the scratch bound the drafter allocated before the shared plan");
    static_assert(G::first(0U, 7U) == 0U && G::first(1017U, 7U) == 1U && G::first(5000U, 0U) == 3977U, "left edge");
    const unsigned widest = run<G>(0U, 4200U);
    check(widest == G::max_chunks(), "the scratch bound is reached", 0U);
    run<G>(65536U - 2200U, 65536U - 8U);
    using S = strix::attn::tagged_block::Plan<16U, 4U, 8U>;  // a small policy: windows shorter than a few chunks
    check(run<S>(0U, 300U) == S::max_chunks(), "small bound reached", 0U);
    if (failures) {
        std::fprintf(stderr, "%d failures\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("tagged block plan: OK");
    return EXIT_SUCCESS;
}
