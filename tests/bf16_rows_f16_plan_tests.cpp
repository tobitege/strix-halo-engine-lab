#include "strix/bf16_rows_f16_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

namespace plan = strix::bf16_rows_f16;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// A PLE-shaped pair: rows x width BF16 input, key width -> key_out, value width -> value_out, FP32 outputs in one
// projections buffer (keys first, values after max_rows key rows), as the PLE launcher lays them out.
struct Pair {
    std::uintptr_t input = 0x100000;
    std::uint64_t in_stride = 0;
    plan::Segment seg[2];
};
Pair pair(std::uint32_t max_rows, std::uint32_t width, std::uint32_t key_out, std::uint32_t value_out) {
    Pair p;
    p.in_stride = width;
    const std::uintptr_t projections = 0x40000000;
    p.seg[0] = {0x10000000, key_out, projections, key_out};
    p.seg[1] = {0x20000000, value_out, projections + std::uintptr_t{max_rows} * key_out * 4U, value_out};
    return p;
}

void qwen4_ple_pair() {
    constexpr std::uint32_t rows = 8192, width = 2048, key = 8192, value = 2048;
    const Pair p = pair(rows, width, key, value);
    const auto a = plan::plan(rows, width, p.input, p.in_stride, p.seg, 2U);
    expect(a.ok, "8192 x 2048 -> [8192 | 2048] admitted");
    expect(a.segments == 2U && a.first_tile[0] == 0U && a.first_tile[1] == 512U && a.first_tile[2] == 640U, "tile split 512 | 128");
    expect(a.tiles == 640U && a.column_blocks == 40U && a.row_blocks == 64U, "grid 64 row blocks x 40 CTA columns");
    expect(plan::segment_of(a, 0U) == 0U && plan::segment_of(a, 511U) == 0U && plan::segment_of(a, 512U) == 1U &&
               plan::segment_of(a, 639U) == 1U, "segment boundaries");
    // Every output of every segment is stored by exactly one live column tile, and each 16-tile CTA column lies in one
    // segment (the device policy picks the segment per CTA).
    std::vector<unsigned> hits(key + value, 0U);
    for (std::uint32_t t = 0; t < a.tiles; ++t) {
        const unsigned s = plan::segment_of(a, t);
        const std::uint32_t base = s == 0U ? 0U : key;
        for (std::uint32_t c = 0; c < plan::kTileOutputs; ++c) {
            const std::uint32_t o = (t - a.first_tile[s]) * plan::kTileOutputs + c;
            expect(o < p.seg[s].outputs, "column inside its segment");
            if (o < p.seg[s].outputs) ++hits[base + o];
        }
    }
    bool once = true;
    for (unsigned h : hits) once = once && h == 1U;
    expect(once, "every output stored exactly once");
    for (std::uint32_t b = 0; b < a.column_blocks; ++b)
        expect(plan::segment_of(a, b * plan::kBlockTiles) == plan::segment_of(a, b * plan::kBlockTiles + plan::kBlockTiles - 1U),
            "CTA column inside one segment");
    // Any row count (a prompt chunk tail) keeps the column plan and rounds the row blocks up.
    const auto tail = plan::plan(129U, width, p.input, p.in_stride, p.seg, 2U);
    expect(tail.ok && tail.row_blocks == 2U && tail.tiles == 640U, "129 rows: two row blocks");
    const auto one = plan::plan(1U, width, p.input, p.in_stride, p.seg, 2U);
    expect(one.ok && one.row_blocks == 1U, "one row admitted");
    // A single segment is a plain projection.
    const auto single = plan::plan(rows, width, p.input, p.in_stride, p.seg, 1U);
    expect(single.ok && single.tiles == 512U && single.first_tile[1] == 512U && plan::segment_of(single, 511U) == 0U, "single segment");
}

void refusals() {
    constexpr std::uint32_t rows = 8192, width = 2048;
    const Pair base = pair(rows, width, 8192, 2048);
    const auto refused = [&](const Pair& p, std::uint32_t r, std::uint32_t w, unsigned n, const char* what) {
        expect(!plan::plan(r, w, p.input, p.in_stride, p.seg, n).ok, what);
    };
    refused(base, 0U, width, 2U, "zero rows");
    refused(base, rows, 2000U, 2U, "width off the 128 multiple");
    refused(base, rows, width, 0U, "no segment");
    refused(base, rows, width, 3U, "more than two segments");
    Pair p = base;
    p.seg[1].outputs = 2048U + 16U;
    p.seg[1].out_stride = p.seg[1].outputs;
    refused(p, rows, width, 2U, "segment outputs off the 256-output CTA column");
    p = base;
    p.input += 8U;
    refused(p, rows, width, 2U, "input not 16-byte aligned");
    p = base;
    p.in_stride = width + 4U;
    refused(p, rows, width, 2U, "input pitch not 16-byte aligned");
    p = base;
    p.in_stride = width - 128U;
    refused(p, rows, width, 2U, "input pitch shorter than the width");
    p = base;
    p.seg[0].weights += 2U;
    refused(p, rows, width, 2U, "weights not 16-byte aligned");
    p = base;
    p.seg[1].out = p.seg[0].out + 4U * 64U;
    refused(p, rows, width, 2U, "value rows overlap key rows");
    p = base;
    p.input = p.seg[0].out;
    refused(p, rows, width, 2U, "input overlaps the outputs");
    p = base;
    p.seg[0].out_stride = p.seg[0].outputs - 16U;
    refused(p, rows, width, 2U, "output pitch shorter than the outputs");
    refused(base, 1U << 20U, 1024U, 2U, "rows * width * 4 reaches 2^32");
    Pair overflowing = pair(3U, 128U, 256U, 256U);
    overflowing.in_stride = std::uint64_t{1} << 63U;
    refused(overflowing, 3U, 128U, 2U, "last input row offset must not wrap to row zero");
    const auto address_end = std::numeric_limits<std::uintptr_t>::max();
    const auto boundary = plan::extent(address_end - 768U, 3U, 128U, 128U, 2U);
    expect(boundary.first == address_end - 768U && boundary.last == address_end, "largest representable end admitted");
    expect(plan::extent(address_end - 767U, 3U, 128U, 128U, 2U).last == 0U,
           "first unrepresentable end refused");
    Pair padded = base;
    padded.in_stride = width + 64U;  // padded pitch, still aligned
    expect(plan::plan(rows, width, padded.input, padded.in_stride, padded.seg, 2U).ok, "padded aligned pitch admitted");
}

}  // namespace

int main() {
    qwen4_ple_pair();
    refusals();
    if (failures) {
        std::fprintf(stderr, "bf16_rows_f16_plan_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("bf16_rows_f16_plan_tests: ok");
    return 0;
}
