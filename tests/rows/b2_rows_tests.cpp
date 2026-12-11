#include "strix/core/rows_plan.hpp"
#include "strix/weight/registry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>

namespace rows = strix::core::rows;
namespace weight = strix::weight;

namespace {

void check(bool condition, const char* description) {
    if (!condition) throw std::runtime_error(description);
}

template<class F>
void rejects(F action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

constexpr std::array formats{
    rows::RoleFormat{weight::Role::attention_q, rows::kMxfp8Rows},
    rows::RoleFormat{weight::Role::attention_k, rows::kMxfp8Rows},
    rows::RoleFormat{weight::Role::head, weight::kBf16WeightStorage},
    rows::RoleFormat{weight::Role::dense_up, rows::kNvfp4Records},
};

rows::RoleJob make_job(weight::Role role, weight::FormatId format, unsigned out, unsigned in) {
    static std::array<std::array<float, 4>, static_cast<std::size_t>(weight::Role::auxiliary) + 1> storage{};
    const auto& bound = storage[static_cast<std::size_t>(role)];
    return {role, {{&bound[0], format, &bound[1]}, out, in, {&bound[2]}, {&bound[3]}, 0, {}}};
}

void occupancy() {
    strix::device::Profile device{};
    device.units = 3;
    auto q = make_job(weight::Role::attention_q, rows::kMxfp8Rows, 128, 7 * 32);
    auto k = make_job(weight::Role::attention_k, rows::kMxfp8Rows, 16, 5 * 32);
    q.policy = k.policy = rows::SplitPolicy::occupancy; // the opt-in identity; the default is the incumbent tree
    const auto head = make_job(weight::Role::head, weight::kBf16WeightStorage, 32, 128);
    const auto nvfp4 = make_job(weight::Role::dense_up, rows::kNvfp4Records, 128, 4 * 128);
    const std::array jobs{q, k, head, nvfp4};
    const auto plan = rows::plan_rows(jobs, formats, 1, device, {32});
    check(plan.target_blocks() == 12 && plan.rows() == 1 && plan.launches().size() == 3, "four waves and format groups");
    const auto& first = plan.launches()[0];
    check(first.launch.tiles.count == 2 && first.launch.tiles.total() == 9 && first.launch.useful_blocks == 17 &&
          first.reaches_wave_target(plan.target_blocks()) && first.roles[1] == weight::Role::attention_k,
          "heterogeneous split counts count only useful blocks in a homogeneous launch");
    check(first.trees[0].splits == 6 && first.trees[1].splits == 5, "rounded-up target and K limit");
    check(plan.launches()[1].launch.splits[0] == 1 && !plan.launches()[1].reaches_wave_target(plan.target_blocks()),
          "unsplit incumbent shortfall");
    const std::array incumbent_jobs{nvfp4.job};
    const auto incumbent = rows::plan({incumbent_jobs, 1}, device);
    check(plan.launches()[2].trees[0].splits == incumbent.launches()[0].splits[0] &&
          plan.launches()[2].trees[0].arithmetic == strix::split_k::kExactName, "incumbent NVFP4 tree");

    const auto solo = rows::plan_rows({&q, 1}, formats, 32, device, {32});
    check(solo.launches()[0].trees[0] == first.trees[0], "group and row invariance");
    const auto capped = rows::plan_rows({&q, 1}, formats, 1, device, {2});
    check(capped.launches()[0].trees[0].splits == 2 && capped.launches()[0].launch.useful_blocks == 4 &&
          !capped.launches()[0].reaches_wave_target(capped.target_blocks()), "backend grid limit and shortfall");
    device.units = 0xffffffffU;
    const auto wide_target = rows::plan_rows({&q, 1}, formats, 1, device, {32});
    check(wide_target.target_blocks() == 4ULL * device.units && wide_target.launches()[0].trees[0].splits == 7,
          "nonwrapping wave count");
    check(wide_target.launches()[0].trees[0].arithmetic == rows::kMxfp8OccupancySplitIdentity &&
          rows::kMxfp8OccupancySplitIdentity != rows::kMxfp8SplitIdentity, "occupancy tree has its own identity");
    q.splits = 8;
    rejects([&] { (void)rows::plan_rows({&q, 1}, formats, 1, device, {32}); });
    q.splits = 2;
    rejects([&] { (void)rows::plan_rows({&q, 1}, formats, 1, device, {1}); });
    std::puts("PASS B2 rows occupancy");
}

void incumbent_default() {
    // A binding that does not ask for occupancy gets the incumbent rows.hpp count for every shape and device size.
    for (const unsigned units : {1U, 3U, 16U, 40U, 0xffffffffU}) {
        strix::device::Profile device{};
        device.units = units;
        for (const unsigned out : {16U, 48U, 64U, 128U, 256U, 4096U}) {
            for (const unsigned chunks : {1U, 2U, 5U, 7U, 8U, 33U, 128U}) {
                const auto q = make_job(weight::Role::attention_q, rows::kMxfp8Rows, out, chunks * 32);
                const std::array one{q.job};
                const auto incumbent = rows::plan({one, 1}, device).launches()[0].splits[0];
                const auto plan = rows::plan_rows({&q, 1}, formats, 1, device, {65535});
                const auto& tree = plan.launches()[0].trees[0];
                check(tree.splits == incumbent && plan.launches()[0].launch.splits[0] == incumbent &&
                      tree.arithmetic == rows::kMxfp8SplitIdentity, "default plan is the incumbent choice");
            }
        }
    }
    // 128 outputs x 224 inputs on one unit: incumbent seven splits; the occupancy tree (two splits) is another
    // identity with other bits on cancelling terms.
    strix::device::Profile device{};
    device.units = 1;
    auto q = make_job(weight::Role::attention_q, rows::kMxfp8Rows, 128, 7 * 32);
    std::array<float, 7 * 32> x{};
    std::array<std::uint8_t, 7 * 32> codes{};
    std::array<std::uint8_t, 7> scales{};
    constexpr std::array values{0x1p26f, 0.0f, 0.0f, -0x1p26f, 1.0f, 0.0f, 0.0f};
    codes.fill(0x40);
    scales.fill(126);
    for (std::size_t c = 0; c < values.size(); ++c) x[c * 32] = values[c];
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    const auto def = rows::plan_rows({&q, 1}, formats, 1, device, {32}).launches()[0].trees[0];
    check(def.splits == 7, "incumbent keeps seven splits");
    check(bits(rows::mxfp8_rows_reference(def, codes, scales, x)) == bits(1.0f), "incumbent cancellation bits");
    q.policy = rows::SplitPolicy::occupancy;
    const auto occ = rows::plan_rows({&q, 1}, formats, 1, device, {32}).launches()[0].trees[0];
    check(occ.splits == 2 && occ.arithmetic == rows::kMxfp8OccupancySplitIdentity, "occupancy opt-in selects two");
    check(occ.range(0).end == 3 && occ.range(1).end == 7, "occupancy chunk ranges");
    check(bits(rows::mxfp8_rows_reference(occ, codes, scales, x)) == bits(0.0f), "occupancy cancellation bits");
    std::puts("PASS B2 rows incumbent default");
}

void split_reference() {
    auto q = make_job(weight::Role::attention_q, rows::kMxfp8Rows, 128, 7 * 32);
    strix::device::Profile device{};
    device.units = 1;
    const std::array incumbent_jobs{q.job};
    const auto incumbent = rows::plan({incumbent_jobs, 1}, device);
    const auto incumbent_splits = incumbent.launches()[0].splits[0];
    std::array<float, 7 * 32> x{};
    std::array<std::uint8_t, 7 * 32> codes{};
    std::array<std::uint8_t, 7> scales{};
    constexpr std::array values{0x1p26f, 1.0f, -0x1p26f, 1.0f, 1.0f, 1.0f, 1.0f};
    codes.fill(0x40);
    scales.fill(126);
    for (std::size_t c = 0; c < values.size(); ++c) x[c * 32] = values[c];
    for (const auto splits : {1U, 3U, incumbent_splits}) {
        q.splits = splits;
        const auto plan = rows::plan_rows({&q, 1}, formats, 1, device, {32});
        const auto& tree = plan.launches()[0].trees[0];
        check(tree.splits == splits && tree.arithmetic == rows::kMxfp8SplitIdentity, "pinned split identity");
        if (splits == 3) {
            const auto a = tree.range(0), b = tree.range(1), c = tree.range(2);
            check(a.begin == 0 && a.end == 2 && b.begin == 2 && b.end == 4 && c.begin == 4 && c.end == 7,
                  "uneven split boundaries");
        }
        const auto expected = splits == 3 ? 3.0f : 4.0f;
        const auto actual = rows::mxfp8_rows_reference(tree, codes, scales, x);
        check(std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected), "split reference bits");
        rejects([&] { (void)rows::mxfp8_rows_reference(tree, codes, std::span{scales}.first(6), x); });
    }
    std::puts("PASS B2 rows split reference");
}

float add_rn(float a, float b) {
    const volatile float value = a + b;
    return value;
}

void all_split_counts() {
    constexpr std::array terms{0x1p26f, -1.0f, 1.0f, -0x1p26f, 0.125f, 64.0f, -4.0f};
    for (unsigned chunks = 1; chunks <= 64; ++chunks) {
        for (unsigned splits = 1; splits <= chunks; ++splits) {
            const rows::SplitTree tree{rows::kMxfp8SplitIdentity, 32, chunks, splits};
            // Independent declared-order construction: assign chunks by explicit
            // split boundaries, accumulate from +0, then fold partials left.
            std::array<float, 64> parts{};
            unsigned split = 0;
            for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                if (chunk == (split + 1U) * chunks / splits) ++split;
                parts[split] = add_rn(parts[split], terms[chunk % terms.size()]);
            }
            float expected = parts[0];
            for (unsigned part = 1; part < splits; ++part) expected = add_rn(expected, parts[part]);

            unsigned next = 0;
            const auto actual = rows::interpret_split_tree(tree, [&](rows::ChunkRange range) {
                check(range.begin == next && range.end > range.begin, "partition is ordered and nonempty");
                next = range.end;
                float value = 0.0f;
                for (unsigned chunk = range.begin; chunk < range.end; ++chunk)
                    value = add_rn(value, terms[chunk % terms.size()]);
                return value;
            });
            check(next == chunks && std::bit_cast<unsigned>(actual) == std::bit_cast<unsigned>(expected),
                  "declared order is bit-exact for every split");
        }
    }
    check(std::signbit(rows::interpret_split_tree(
              {rows::kMxfp8SplitIdentity, 32, 1, 1}, [](rows::ChunkRange) { return -0.0f; })),
          "merge starts at the first partial");
    rejects([] { (void)rows::interpret_split_tree({}, [](rows::ChunkRange) { return 0.0f; }); });
    std::puts("PASS RowsPlan declared split tree all counts");
}

void fixed_chain_placement() {
    constexpr std::array partials{0x1p26f, 1.0f, -0x1p26f, -0.5f, 0.125f, -1.0f, 4.0f, 2.0f};
    const auto fold = [](const auto& values) {
        float sum = values[0];
        for (unsigned chain = 1; chain < values.size(); ++chain) sum = add_rn(sum, values[chain]);
        return std::bit_cast<unsigned>(sum);
    };
    constexpr unsigned chains = static_cast<unsigned>(partials.size());
    for (unsigned splits = 1; splits <= chains; ++splits) {
        std::array<float, chains> published{};
        unsigned visited = 0;
        for (unsigned cta = 0; cta < splits; ++cta) {
            const auto part = rows::split_range(chains, splits, cta);
            for (unsigned chain = part.begin; chain < part.end; ++chain) {
                published[chain] = partials[chain];
                ++visited;
            }
        }
        check(visited == chains && fold(published) == fold(partials), "fixed chains survive every physical split");
    }
    std::puts("PASS RowsPlan fixed K-chain placement splits=1..8");
}

float decode_lane(unsigned row) {
    // The HIP tight rows contract: each lane owns its ascending K chains,
    // followed by xor offsets 16,8,4,2,1. Row placement never enters the sum.
    std::array<float, 32> lanes{};
    constexpr std::array terms{0x1p26f, -1.0f, 1.0f, -0x1p26f, 0.125f, 64.0f, -4.0f};
    for (unsigned lane = 0; lane < lanes.size(); ++lane)
        for (unsigned chunk = lane; chunk < 127; chunk += 32)
            for (unsigned j = 0; j < 16; ++j)
                lanes[lane] = add_rn(lanes[lane], terms[(row + chunk + j) % terms.size()]);
    for (unsigned stride = 16; stride != 0; stride /= 2U) {
        const auto prev = lanes;
        for (unsigned lane = 0; lane < lanes.size(); ++lane)
            lanes[lane] = add_rn(prev[lane], prev[lane ^ stride]);
    }
    return lanes[0];
}

void verify_grids() {
    const auto wave_goal = rows::wave_target(40);
    const auto three = rows::row_grid(32, 64, 8, 32, wave_goal);
    check(three.reaches_wave_target() && three.row_blocks == 4 && three.rows_per_block == 8,
          "choose the largest uniform bucket that meets the target");
    constexpr std::array hip_shapes{rows::RowGridShape{3, 16}, rows::RowGridShape{5, 8},
                                     rows::RowGridShape{9, 1}};
    check(rows::row_grid(64, hip_shapes, wave_goal).rows_per_block == 1 &&
          rows::row_grid(64, hip_shapes, rows::wave_target(8)).rows_per_block == 8,
          "select the widest supported bucket that meets the device target");
    const auto too_small = rows::row_grid(16, 32, 8, 32, wave_goal);
    check(!too_small.reaches_wave_target() && too_small.blocks == 64, "report physical shortfall");
    check(rows::row_grid(0, 128, 16, 16).row_blocks == 0 &&
          rows::row_grid(64, 0, 16, 16).row_blocks == 0 &&
          rows::row_grid(64, 128, 16, 8).row_blocks == 0, "invalid grid geometry");
    for (unsigned pass : {16U, 17U, 32U, rows::kWideVerifyRows}) {
        for (const auto grid : {rows::row_grid(pass, 64, 8, 32, wave_goal),
                                rows::row_grid(pass, 64, 16, 16, wave_goal)}) {
            std::array<unsigned, rows::kWideVerifyRows> bits{};
            unsigned visited = 0;
            for (unsigned block = 0; block < grid.row_blocks; ++block) {
                const unsigned first = block * grid.rows_per_block;
                const unsigned live = std::min(pass - first, grid.rows_per_block);
                for (unsigned r = 0; r < live; ++r)
                    bits[visited++] = std::bit_cast<unsigned>(decode_lane(first + r));
            }
            check(visited == pass, "every live row is visited exactly once");
            for (unsigned r = 0; r < pass; ++r)
                check(bits[r] == std::bit_cast<unsigned>(decode_lane(r)), "pass width leaves every lane's bits unchanged");
        }
    }
    const auto head = make_job(weight::Role::head, weight::kBf16WeightStorage, 1024, 256);
    strix::device::Profile device{};
    device.units = 40;
    const auto group = [&] (unsigned pass, rows::RowDomain domain) {
        return rows::plan({{&head.job, 1}, pass, 0, rows::Packing::fewest_launches, domain}, device);
    };
    check(group(64, rows::RowDomain::verify).rows() == 64, "wide verify stays in the rows family");
    check(rows::plan_rows({&head, 1}, formats, 64, device, {32}).rows() == 64,
          "role plan supports wide unsplit rows");
    rejects([&] { (void)group(65, rows::RowDomain::verify); });
    rejects([&] { (void)group(64, rows::RowDomain::incumbent); });
    std::puts("PASS RowsPlan lane bits widths=16,17,32,64");
}

void admission() {
    auto q = make_job(weight::Role::attention_q, rows::kMxfp8Rows, 16, 32);
    strix::device::Profile device{};
    device.units = 1;
    rejects([&] { (void)rows::plan_rows({&q, 1}, {}, 1, device, {32}); });
    const std::array duplicates{formats[0], formats[0]};
    rejects([&] { (void)rows::plan_rows({&q, 1}, duplicates, 1, device, {32}); });
    q.job.w.format.revision = 2;
    rejects([&] { (void)rows::plan_rows({&q, 1}, formats, 1, device, {32}); });

    alignas(8) std::array<std::int8_t, 128> codes{};
    const std::array<float, 4> deltas{};
    const std::array<std::int32_t, 4> sums{};
    rows::A8ReadView view{codes.data(), deltas.data(), sums.data(), 2, 32, 64};
    const auto admit = [&] { rows::validate_a8_consumer(view, 2, 32, weight::kQ8WeightStorage, weight::Exactness::fast); };
    admit();
    view.sums = nullptr;
    admit();
    rejects([&] { rows::validate_a8_consumer(view, 2, 32, weight::kQ8WeightStorage, weight::Exactness::legacy_bitwise); });
    rejects([&] { rows::validate_a8_consumer(view, 2, 32, weight::kBf16WeightStorage, weight::Exactness::fast); });
    rejects([&] { rows::validate_a8_consumer(view, 1, 32, weight::kQ8WeightStorage, weight::Exactness::fast); });
    view.stride = 40;
    rejects(admit);
    view.stride = 64;
    ++view.codes;
    rejects(admit);
    view.codes = codes.data();
    view.deltas = nullptr;
    rejects(admit);
    std::puts("PASS B2 rows role and A8 admission");
}

}  // namespace

int main() {
    try {
        occupancy();
        incumbent_default();
        split_reference();
        all_split_counts();
        fixed_chain_placement();
        verify_grids();
        admission();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL B2 rows: %s\n", error.what());
        return 1;
    }
    return 0;
}
