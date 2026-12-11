#include "strix/moe/route_file.hpp"
#include "strix/moe_plan.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr std::array<std::uint32_t, 3> capacities{16, 32, 48};

void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Exception, typename Operation>
void expect_error(Operation&& operation, const char* message) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::uint64_t padding(const strix::MoeExpertExecutionPlan& plan) {
    std::uint64_t total = 0;
    for (const auto& tile : plan.batches) total += tile.tile_rows - tile.logical_rows;
    return total;
}

void verify_tiles(const strix::MoeGroupingPlan& csr, const strix::MoeExpertExecutionPlan& plan,
                  std::span<const std::uint32_t> ids, std::uint32_t top_k) {
    expect(plan.assignments == ids.size() && plan.expert_batches == plan.batches.size() &&
               plan.grouped_weight_traversals == plan.batches.size(),
           "wrong plan totals");
    std::vector<bool> covered(ids.size());
    std::vector<float> restored(ids.size());
    constexpr std::array<float, 4> values{1.e20F, 1.F, -1.e20F, 0.25F};
    std::uint64_t next = 0;
    for (const auto& tile : plan.batches) {
        const auto end = tile.assignment_offset + tile.logical_rows;
        expect(tile.assignment_offset == next && tile.logical_rows > 0 && tile.logical_rows <= tile.tile_rows &&
                   tile.assignment_offset >= csr.expert_offsets[tile.expert] &&
                   end <= csr.expert_offsets[std::size_t{tile.expert} + 1U],
               "out-of-order tile, invalid tail, or merged different experts");
        for (; next < end; ++next) {
            const auto slot = csr.assignment_slots[next];
            const auto original = std::size_t{csr.assignment_rows[next]} * top_k + slot;
            expect(original < ids.size() && !covered[original] && ids[original] == tile.expert,
                   "tile must cover each original row/slot of its expert once");
            covered[original] = true;
            restored[original] = values[slot % values.size()];
        }
    }
    expect(next == ids.size(), "CSR coverage must be complete");
    for (std::size_t base = 0; base < ids.size(); base += top_k) {
        float original = 0.F;
        float tiled = 0.F;
        for (std::uint32_t slot = 0; slot < top_k; ++slot) {
            original += values[slot % values.size()];
            tiled += restored[base + slot];
        }
        expect(std::bit_cast<std::uint32_t>(original) == std::bit_cast<std::uint32_t>(tiled),
               "original slot-order reduction must be bitwise identical");
    }
}

void golden_plans() {
    // Expert counts [0, 33, 34, 1], with both slot permutations represented.
    std::vector<std::uint32_t> ids;
    for (std::uint32_t row = 0; row < 33; ++row) {
        ids.push_back(row % 2 == 0 ? 1U : 2U);
        ids.push_back(row % 2 == 0 ? 2U : 1U);
    }
    ids.insert(ids.end(), {3, 2});
    const strix::MoeRouteRequest request{34, 2, 4, 1000, ids};
    const auto csr = strix::build_moe_grouping_plan(request);
    expect(csr.expert_offsets == std::vector<std::uint64_t>({0, 0, 33, 67, 68}),
           "golden CSR offsets");
    constexpr std::array<std::uint64_t, 4> uniform{1000, 1000, 1000, 1000};
    const auto legacy = strix::plan_tiles(csr, {}, uniform, strix::MoeTileSchedule::legacy);
    const auto pair = strix::plan_tiles(csr, std::span(capacities).first(2), uniform);
    const auto wide = strix::plan_tiles(csr, capacities, uniform);
    expect(legacy.expert_batches == 11 && legacy.grouped_weight_bytes == 11000 &&
               pair.expert_batches == 5 && pair.grouped_weight_bytes == 5000 && padding(pair) == 44 &&
               wide.expert_batches == 3 && wide.grouped_weight_bytes == 3000 && padding(wide) == 44,
           "golden traversal, byte and padding totals");
    expect(pair.batches[0].tile_rows == 32 && pair.batches[0].logical_rows == 32 &&
               pair.batches[1].tile_rows == 16 && pair.batches[1].logical_rows == 1 &&
               wide.batches[0].tile_rows == 48 && wide.batches[0].logical_rows == 33 &&
               wide.batches.back().tile_rows == 16 && wide.batches.back().expert == 3,
           "merge adjacent slabs of the same expert and pick the smallest fitting tail");
    verify_tiles(csr, legacy, ids, 2);
    verify_tiles(csr, pair, ids, 2);
    verify_tiles(csr, wide, ids, 2);

    constexpr std::array<std::uint64_t, 4> mixed{0, 1000, 2000, 3000};
    const auto mixed_pair = strix::plan_tiles(csr, std::span(capacities).first(2), mixed);
    const auto mixed_wide = strix::plan_tiles(csr, capacities, mixed);
    expect(mixed_pair.direct_weight_bytes == 104000 && mixed_pair.grouped_weight_bytes == 9000 &&
               mixed_wide.grouped_weight_bytes == 6000 && mixed_wide.grouped_weight_bytes_saved == 98000,
           "mixed expert costs must weight each tile by its own expert's bytes");
    constexpr std::array<std::uint64_t, 4> overflow{0, std::numeric_limits<std::uint64_t>::max(), 1, 1};
    expect_error<std::overflow_error>([&] { (void)strix::plan_tiles(csr, capacities, overflow); },
                                      "byte multiplication overflow");
    constexpr std::array<std::uint32_t, 2> two_experts{0, 1};
    constexpr std::array<std::uint64_t, 2> too_many_bytes{std::numeric_limits<std::uint64_t>::max(), 1};
    const auto two_assignments = strix::build_moe_grouping_plan({1, 2, 2, 0, two_experts});
    expect_error<std::overflow_error>([&] { (void)strix::plan_tiles(two_assignments, capacities, too_many_bytes); },
                                      "byte sum overflow");
    expect_error<std::invalid_argument>([&] { (void)strix::plan_tiles(csr, {}, mixed); }, "missing capacities");
    constexpr std::array<std::uint32_t, 2> duplicate{16, 16};
    expect_error<std::invalid_argument>([&] { (void)strix::plan_tiles(csr, duplicate, mixed); }, "duplicate capacity");
    expect_error<std::invalid_argument>([&] { (void)strix::plan_tiles(csr, capacities, std::span(mixed).first(3)); },
                                        "missing expert bytes");
    auto malformed = csr;
    malformed.expert_offsets[1] = 34;
    expect_error<std::invalid_argument>([&] { (void)strix::plan_tiles(malformed, capacities, mixed); }, "invalid offsets");
    const strix::MoeGroupingPlan empty{0, 0, {0}, {}, {}};
    expect(strix::plan_tiles(empty, capacities, {}).batches.empty(), "empty CSR");
    std::cout << "golden 68 assignments: 11/11000 -> 5/5000 -> 3/3000\n";
}

void replay_traces() {
    constexpr std::uint32_t top_k = 8;
    constexpr std::uint32_t experts = 64 * top_k;  // Supports entirely distinct IDs at the widest test width.
    constexpr std::array<std::uint32_t, 3> widths{8, 40, 64};
    constexpr std::array<std::uint64_t, 3> repeated_legacy_tiles{8, 40, 64};
    constexpr std::array<std::uint64_t, 3> repeated_tiles{8, 8, 16};
    constexpr std::array<std::uint64_t, 3> repeated_pair_tiles{8, 16, 16};
    constexpr std::array<std::uint64_t, 3> repeated_padding{64, 64, 0};
    const std::vector<std::uint64_t> bytes(experts, 1000);
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("strix-moe-tiles-" + std::to_string(unique) + ".rte");
    struct TempTrace {
        std::filesystem::path path;
        ~TempTrace() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } temp{path};
    {
        strix::moe::RouteTapConfig config;
        config.out_path = path.string();
        config.stats_on = true;
        strix::moe::RouteTap tap(config);
        for (const auto rows : widths) {
            std::vector<std::uint32_t> ids(std::size_t{rows} * top_k);
            std::vector<float> weights(ids.size(), 0.125F);
            std::iota(ids.begin(), ids.end(), 0U);
            expect(!tap.on_call(0, rows, top_k, ids.data(), weights.data()), "stats must preserve unique routes");
            for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::uint32_t>(i % top_k);
            expect(!tap.on_call(1, rows, top_k, ids.data(), weights.data()), "stats must preserve repeated routes");
        }
        const auto& stats = tap.stats();
        expect(stats.layers.at(0).u_sum == 896 && stats.layers.at(1).u_sum == 24, "tap distinct expert totals");
    }

    std::size_t call = 0;
    strix::moe::RouteTap::for_each_record_ids(path.string(), [&](const auto& record, const auto ids) {
        expect(call < widths.size() * 2 && record.layer == call % 2 && record.rows == widths[call / 2],
               "replay must retain call order and dimensions");
        const auto csr = strix::build_moe_grouping_plan({record.rows, record.top_k, experts, 0, ids});
        const auto legacy = strix::plan_tiles(csr, {}, bytes, strix::MoeTileSchedule::legacy);
        const auto pair = strix::plan_tiles(csr, std::span(capacities).first(2), bytes);
        const auto wide = strix::plan_tiles(csr, capacities, bytes);
        const bool repeated = record.layer == 1;
        const auto tiles = repeated ? repeated_tiles[call / 2] : ids.size();
        const auto pair_tiles = repeated ? repeated_pair_tiles[call / 2] : ids.size();
        const auto legacy_tiles = repeated ? repeated_legacy_tiles[call / 2] : ids.size();
        const auto pad = repeated ? repeated_padding[call / 2] : ids.size() * 15;
        expect(legacy.expert_batches == legacy_tiles && legacy.grouped_weight_bytes == legacy_tiles * 1000 &&
                   pair.expert_batches == pair_tiles && pair.grouped_weight_bytes == pair_tiles * 1000 &&
                   wide.expert_batches == tiles && wide.grouped_weight_bytes == tiles * 1000 && padding(wide) == pad,
               "replayed tile and byte totals");
        verify_tiles(csr, legacy, ids, top_k);
        verify_tiles(csr, pair, ids, top_k);
        verify_tiles(csr, wide, ids, top_k);
        ++call;
    });
    expect(call == widths.size() * 2, "every record must replay");
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    expect_error<std::runtime_error>(
        [&] { strix::moe::RouteTap::for_each_record_ids(path.string(), [](const auto&, const auto) {}); },
        "truncated route payload must fail in offline replay");
    std::cout << "trace replay M8/M40/M64, unique/repeated routes: PASS\n";
}

}  // namespace

int main() {
    try {
        golden_plans();
        replay_traces();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
