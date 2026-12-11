// Host isolation of the QSA indexer sparse integer mapping oracle (tests/qsa_index_mapping_cells.hpp): for every
// described model and pattern, the expected bytes equal the FP64 dot of the operand bits and both device route orders
// (exact batch chains/tree, WMMA K16 panels) with BF16 stores. A mismatch in the HIP fixture on a cell that passes here
// is a device route fault, not an oracle fault. Prints one line per cell with the digest the HIP fixture also prints.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

#include "qsa_index_mapping_cells.hpp"

namespace {
namespace m = strix::test::qsa_index_mapping;
int failures = 0;
void expect(bool ok, const char* what, const m::Cell& c) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s model=%.*s pattern=%u\n", what, static_cast<int>(c.model.size()), c.model.data(), c.pattern);
}
void check_cell(const m::Cell& c) {
    expect(m::planes_disjoint(c.planes, c.width), "planes overlap or leave the width", c);
    expect(c.width % 256U == 0U && c.q % 64U == 0U && c.outputs % 64U == 0U, "cell outside both route geometries", c);
    std::size_t oracle = 0U, exact = 0U, wmma = 0U, nonzero = 0U;
    for (unsigned r = 0U; r < m::kRows; ++r)
        for (unsigned o = 0U; o < c.outputs; ++o) {
            const float want = c.expected[static_cast<std::size_t>(r) * c.outputs + o];
            nonzero += want != 0.0F;
            oracle += m::fp64_dot(c, r, o) != static_cast<double>(want);
            exact += m::exact_route(c, r, o) != want;
            wmma += m::wmma_route(c, r, o) != want;
        }
    expect(oracle == 0U, "expected differs from the FP64 dot of the operand bits", c);
    expect(exact == 0U, "expected differs from the exact batch route order", c);
    expect(wmma == 0U, "expected differs from the WMMA panel route order", c);
    expect(nonzero > c.expected.size() / 2U, "cell is mostly zero (weak mapping evidence)", c);
    std::printf("QSA_MAPPING_CELL model=%.*s pattern=%u width=%u q=%u outputs=%u oracle_mismatch=%zu exact_mismatch=%zu "
                "wmma_mismatch=%zu nonzero=%zu digest=%016" PRIx64 "\n",
        static_cast<int>(c.model.size()), c.model.data(), c.pattern, c.width, c.q, c.outputs, oracle, exact, wmma, nonzero,
        m::expected_digest(c));
}
}  // namespace

int main() {
    for (const auto& shape : strix::qsa_shape::kDescribed)
        for (unsigned pattern = 0U; pattern < 2U; ++pattern) check_cell(m::build(pattern, shape));
    // Negatives: the checks must catch a colliding plane layout and a corrupted expected byte.
    {
        const auto c = m::build(0U, "collide", 32U, 64U, 64U);
        if (m::planes_disjoint(c.planes, c.width)) { ++failures; std::fprintf(stderr, "FAIL negative: hidden 32 planes not flagged\n"); }
    }
    {
        auto c = m::build(1U, strix::qsa_shape::kDescribed[0]);
        c.expected[4] += 1.0F;
        if (m::fp64_dot(c, 0U, 4U) == static_cast<double>(c.expected[4]) || m::wmma_route(c, 0U, 4U) == c.expected[4]) {
            ++failures; std::fprintf(stderr, "FAIL negative: corrupted expected byte not flagged\n");
        }
    }
    if (failures != 0) { std::fprintf(stderr, "qsa index mapping cells: %d failure(s)\n", failures); return EXIT_FAILURE; }
    std::printf("qsa index mapping cells passed\n");
    return EXIT_SUCCESS;
}
