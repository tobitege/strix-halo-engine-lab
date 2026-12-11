#include "attn_core/decode_lane_tile.hpp"
#include "attn_core/dense_flash_keysplit.hpp"
#include "strix/attn/decode_plan.hpp"
#include "serve/resident_attention_layout.hpp"
#include "strix/serve/resident_kv_format.hpp"
#include "strix/session/kv_form_matrix.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <sstream>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace {

using strix::attn_core::DecodeLaneTile;
using Panel = strix::attn_core::DecodeQueryPanel<3U, 16U>;

void query_panels() {
    static_assert(Panel::positions == 5U);
    for (unsigned rows = 1U; rows <= DecodeLaneTile::rows; ++rows) {
        std::array<unsigned, DecodeLaneTile::rows * 3U> owners{};
        unsigned panels = 0U;
        for (unsigned panel = 0U; Panel::row(panel, 0U) < rows; ++panel) {
            ++panels;
            for (unsigned query = 0U; query < 16U; ++query) {
                const auto row = Panel::row(panel, query);
                if (Panel::valid(query) && row < rows) ++owners[row * 3U + Panel::head(query)];
            }
        }
        assert(panels == (rows <= 5U ? 1U : 2U));
        for (unsigned i = 0U; i < owners.size(); ++i) assert(owners[i] == (i < rows * 3U ? 1U : 0U));
    }
}

void sliding_split_rows() {
    using strix::attn_core::DecodeStepKeySplit;
    using strix::attn_core::mask::window_lo;
    constexpr unsigned window = 1024U, ring = 1088U;
    constexpr unsigned rows = DecodeLaneTile::rows;
    constexpr unsigned grid = DecodeStepKeySplit::max_splits;
    constexpr std::array<unsigned, rows> expected{9U, 9U, 9U, 8U, 9U, 9U, 9U, 9U};
    for (unsigned position : {1148U, 16380U, 32764U}) {
        const auto first_key = window_lo(position, window), last_key = position + rows - 1U;
        const auto plan = DecodeStepKeySplit::plan(first_key, last_key, grid);
        assert(plan.keys_per_split == DecodeStepKeySplit::key_unit);
        for (unsigned row = 0U; row < rows; ++row) {
            const auto first = window_lo(position + row, window);
            const auto last = position + row;
            const auto first_shard = plan.shard(first), last_shard = plan.shard(last);
            assert(last_shard - first_shard + 1U == expected[row]);
            std::array<unsigned, grid> records{};
            std::array<bool, ring> physical{};
            unsigned visible = 0U;
            for (unsigned key = first_key; key <= last_key; ++key) {
                if (!strix::attn_core::mask::causal_ok(key, last, first)) continue;
                const auto shard = plan.shard(key);
                assert(shard - plan.shard(first_key) < grid);
                ++records.at(shard - first_shard);
                assert(!physical.at(key % ring));
                physical[key % ring] = true;
                ++visible;
            }
            assert(visible == window);
            for (unsigned shard = 0U; shard < grid; ++shard) assert((records[shard] > 0U) == (shard < expected[row]));
        }
    }
}

void windows() {
    // All partitions of 12 packed rows, including a full verify window
    // starting behind a singleton and runs longer than a query tile.
    constexpr unsigned width = 12U;
    for (unsigned boundaries = 0U; boundaries < 1U << (width - 1U); ++boundaries) {
        const auto continues = [&](unsigned i) { return (boundaries & (1U << (i - 1U))) == 0U; };
        unsigned cursor = 0U;
        for (unsigned first = 0U; first < width; ++first) {
            const auto count = DecodeLaneTile::count(first, width, continues);
            if (first < cursor) {
                assert(count == 0U);
                continue;
            }
            assert(first == cursor);
            assert(count != 0U && count <= DecodeLaneTile::rows);
            for (unsigned offset = 1U; offset < count; ++offset) assert(continues(first + offset));
            cursor += count;
            assert(count == DecodeLaneTile::rows || cursor == width || !continues(cursor));
        }
        assert(cursor == width);
    }
}

void plans() {
    using namespace strix::attn;
    static_assert(DecodePlan::workspace_row_pairs(512U, 4096U) == 256U);
    static_assert(DecodePlan::workspace_row_pairs(512U, 16384U) == 1024U);
    static_assert(DecodePlan::workspace_row_pairs(1024U, 32768U) == 2048U);
    DecodeRequestShape eight{};
    eight.add(8U, 2016U);
    assert(eight.partial_rows(512U) == 8U && eight.graph_key() != 0U);
    const auto full = plan_decode(eight, 3U, 2048U, 8U, 128U, 16U);
    assert(full.matrix_rows == 32U && full.tile_rows == 10U && full.tiles == 1U && full.splits == 16U);
    assert(full.key_block == 32U && full.reason == DecodePlanReason::packed);
    assert(full.key_bound == 2048U);
    assert(plan_decode(eight, 3U, 2048U, 8U, 16U, 16U).reason == DecodePlanReason::full_wave);
    assert(plan_decode(eight, 3U, 2048U, 8U, 17U, 16U).splits == 3U);
    assert(plan_decode(eight, 3U, kDecodeShortMaxKeys, 8U, 16U, 16U).matrix_rows == 0U);
    const auto crossover = plan_decode(eight, 3U, kDecodeShortMaxKeys + 1U, 8U, 16U, 16U);
    assert(crossover.matrix_rows == 32U && crossover.splits == 2U && crossover.key_block == 64U);
    const auto fallback = plan_decode(eight, 3U, 2048U, 8U, 128U);
    assert(fallback.matrix_rows == 0U && fallback.tile_rows == 4U && fallback.tiles == 2U && fallback.splits == 1U);
    assert(fallback.reason == DecodePlanReason::cta_supply);
    assert(plan_decode(eight, 3U, 511U, 8U, 128U, 16U).matrix_rows == 0U);
    assert(plan_decode(eight, 3U, 2048U, 8U, 128U, 16U, 128U).splits == 8U);
    assert(plan_decode(eight, 3U, 16384U, 8U, 128U, 16U).key_block == 64U);
    assert(plan_decode(eight, 3U, 32768U, 8U, 128U, 16U).key_block == 128U);
    assert(plan_decode(eight, 3U, 32768U, 8U, 128U, 16U, 0U, 64U).key_block == 64U);
    assert(plan_decode(eight, 3U, 32768U, 8U, 128U, 16U, 32U).key_block == 32U);
    assert(plan_decode(eight, 3U, 16384U, 8U, 128U, 3U).splits == 3U);

    DecodeRequestShape cohort{};
    for (unsigned i = 0; i < 7U; ++i) cohort.add(3U);
    assert(plan_decode(cohort, 3U, 2048U, 8U, 128U, 16U).reason == DecodePlanReason::width_band);
    cohort.add(3U);
    assert(plan_decode(cohort, 3U, 2048U, 8U, 128U, 16U).reason == DecodePlanReason::width_band);
    const auto long_c8 = plan_decode(cohort, 3U, 16384U, 8U, 128U, 16U);
    assert(long_c8.matrix_rows == 16U && long_c8.splits == 2U && long_c8.key_block == 64U);
    const auto saturated = plan_decode(cohort, 3U, 32768U, 8U, 64U, 16U, 128U);
    assert(saturated.reason == DecodePlanReason::long_context && saturated.matrix_rows == 16U && saturated.splits == 2U);
    assert(plan_decode(cohort, 2U, 16384U, 8U, 128U, 16U).tile_rows == 8U);
    assert(plan_decode(cohort, 16U, 16384U, 8U, 128U, 16U).matrix_rows == 0U);
    for (unsigned requests : {1U, 8U, 32U, 64U}) {
        DecodeRequestShape wide{};
        for (unsigned i = 0; i < requests; ++i) wide.add(8U);
        const auto plan = plan_decode(wide, 3U, 2048U, 8U, 188U, 16U);
        if (requests == 1U) {
            assert(plan.matrix_rows == 32U && plan.splits == 16U && plan.tiles == 1U);
        } else {
            assert(plan.matrix_rows == 0U && plan.splits == 1U && plan.tiles == requests * 2U);
            assert(plan.reason == (requests == 8U ? DecodePlanReason::width_band : DecodePlanReason::full_wave));
        }
        for (unsigned keys : {16384U, 32768U}) {
            const auto planned = plan_decode(wide, 3U, keys, 8U, 188U, 16U);
            assert(planned.matrix_rows == 32U && planned.splits >= 2U && planned.tiles == requests);
            assert(planned.reason == DecodePlanReason::long_context && planned.key_block == (keys == 16384U ? 64U : 128U));
            const auto no_scratch = plan_decode(wide, 3U, keys, 8U, 188U);
            assert(no_scratch.reason == DecodePlanReason::cta_supply && no_scratch.splits == 1U);
        }
    }
    assert(DecodeRequestShape{}.graph_key() == 0U);
    assert(plan_decode({64U, 1U, 64U}, 3U, 65536U, 8U, 128U, 16U).matrix_rows == 0U);

    DecodeRequestShape replay{};
    replay.add(8U, 2040U);
    assert(replay.graph_key() == eight.graph_key());
    replay.last_key = 2049U;
    assert(replay.graph_key() != eight.graph_key() && replay.key_bound(65536U, 0U) == kDecodeShortMaxKeys);
    replay.last_key = 16384U;
    assert(replay.key_bound(65536U, 0U) == kDecodeMediumMaxKeys);
    assert(replay.key_bound(16384U, 0U) == 16384U);
    assert(replay.key_bound(65536U, 1024U) == 1031U);
    replay.last_key = 32768U;
    assert(replay.key_bound(65536U, 0U) == 65536U);
    replay.last_key = 128U;
    assert(replay.key_bound(65536U, 0U) < kDecodeSplitMinKeys);

    using namespace strix::exec;
    for (unsigned rows : {1U, 2U, 7U, 8U, 16U, 17U, 32U, 33U, UINT32_MAX}) {
        assert((tensor_cuda_row_weight_route(CudaRowWeightRole::attention, rows) == CudaRowWeightRoute::w8a16) ==
               (rows <= 16U));
        assert((tensor_cuda_row_weight_route(CudaRowWeightRole::head, rows) == CudaRowWeightRoute::w8a8) ==
               (rows >= 17U && rows <= 32U));
        assert(cuda_width_band(rows, 2048U).route ==
               (rows == 1U ? CudaDecodeRoute::underfilled : CudaDecodeRoute::incumbent));
        assert(cuda_width_band(rows, 16384U).route == CudaDecodeRoute::long_context);
    }

    std::array<DecodeRequestTile, 4> tiles{};
    const auto count = describe_decode_tiles(16U, 5U,
        [](unsigned row) { return row != 0U && row != 4U && row < 14U; },
        [](unsigned row) { return row != 3U && row != 4U && row != 5U && row < 14U; },
        [&](unsigned i, DecodeRequestTile tile) { tiles.at(i) = tile; });
    assert(count == 4U);
    assert(tiles[0].first_row == 1U && tiles[0].live_rows == 2U);
    assert(tiles[1].first_row == 3U && tiles[1].live_rows == 1U);
    assert(tiles[2].first_row == 5U && tiles[2].live_rows == 5U);
    assert(tiles[3].first_row == 10U && tiles[3].live_rows == 4U);

    for (unsigned block : {32U, 64U, 128U}) {
        for (unsigned begin : {0U, 1U, 127U, 1151U}) {
            for (unsigned keys : {1U, 129U, 511U, 2048U}) {
                const auto grid = DecodeKeyBlocks::cover(begin, begin + keys, block);
                assert(grid.begin <= begin && grid.begin + block > begin);
                assert(grid.begin + (grid.blocks - 1U) * block < begin + keys);
                assert(grid.begin + grid.blocks * block >= begin + keys);
                for (unsigned splits = 1U; splits <= DecodePlan::max_splits; ++splits) {
                    std::array<unsigned, 65> owners{};
                    for (unsigned s = 0; s < splits; ++s)
                        for (unsigned i = 0; i < grid.for_split(s, splits); ++i) ++owners.at(s + i * splits);
                    for (unsigned i = 0; i < owners.size(); ++i) assert(owners[i] == (i < grid.blocks ? 1U : 0U));
                }
            }
        }
    }
}

void mixed_length_eager_visit() {
    using namespace strix::attn;
    std::array<lanes::PreparedBf16Lane, 18U> visit{};
    std::array<std::uint16_t, 10U> slots{};
    for (unsigned row = 0U; row < visit.size(); ++row) {
        const auto request = row / 4U;
        visit[row] = {&slots[2U * request], &slots[2U * request + 1U],
                      (request < 4U ? 1024U : 20000U) + row % 4U, 32768U, 0U};
    }
    const auto plan = [](std::span<const lanes::PreparedBf16Lane> rows) {
        const auto shape = describe_prepared_decode_visit(rows);
        return plan_decode(shape, 3U, shape.visible_keys(shape.last_key, 0U), 8U, 188U, 1U, 32U);
    };
    const auto first = lanes::make_block(visit, 0U);
    const auto last = lanes::make_block(visit, 1U);
    assert(plan({first.lane, first.count}).reason == DecodePlanReason::width_band);
    assert(plan({last.lane, last.count}).reason == DecodePlanReason::long_context);
    const auto together = plan(visit);
    assert(together.reason == DecodePlanReason::long_context && together.matrix_rows == 16U &&
           together.key_bound == 20002U && together.splits == 1U && together.tiles == 5U);

    unsigned tiles = 0U;
    for (const auto& block : {first, last}) {
        unsigned covered = 0U;
        tiles += describe_prepared_decode_tiles({block.lane, block.count}, [&](unsigned, DecodeRequestTile tile) {
            assert(tile.first_row == covered && tile.live_rows <= together.tile_rows);
            covered += tile.live_rows;
        });
        assert(covered == block.count);
    }
    assert(tiles == together.tiles);
}

struct Math {
    static float exp2(float x) { return std::exp2(x); }
    static float fma(float a, float b, float c) { return std::fma(a, b, c); }
};

void split_sink() {
    using namespace strix::attn_core::dense;
    // FP32 normalized outputs (4, 8) and log2 masses (2, 1). The third
    // shard contains no keys for this row. A sink of mass 8 contributes once.
    const std::array<float, 9> partials{2.0F, 1.0F, 4.0F, 1.0F, 1.0F, 8.0F, 0.0F, 0.0F, 999.0F};
    const BlockSplitRecords records{partials.data(), 3U, 3U};
    assert((merge_block_split_component<Math, true>(records, 0U, 3.0F) == 32.0F / 14.0F));
    assert(merge_block_split_component<Math>(records, 0U) == 32.0F / 6.0F);
}

// Exercise the real record fold with nonuniform terms and a sink. The
// simulated producer walks the exact blocks that a packed CTA would visit.
float split_image(strix::attn::DecodeRowSplit scan, unsigned position, unsigned window) {
    using Row = strix::attn::DecodeRowSplit;
    std::array<float, 3U * Row::max_splits> records{};
    const unsigned first = strix::attn_core::mask::window_lo(position, window);
    unsigned visited = 0U;
    for (unsigned shard = 0; shard < scan.splits; ++shard) {
        const auto offset = scan.block_offset(shard);
        assert(scan.keys.for_split(offset, scan.splits) != 0U);
        float value = 0.0F, mass = 0.0F;
        for (unsigned block = offset; block < scan.keys.blocks; block += scan.splits) {
            const unsigned key0 = scan.keys.begin + block * Row::key_block;
            assert((key0 / Row::key_block) % scan.splits == shard);
            for (unsigned key = std::max(first, key0); key <= position && key < key0 + Row::key_block; ++key) {
                ++visited;
                const float weight = 1.0F / static_cast<float>(1U + key % 71U);
                value = std::fma(weight, static_cast<float>(static_cast<int>(key % 19U) - 9), value);
                mass += weight;
            }
        }
        assert(mass != 0.0F);
        records[3U * shard] = std::log2(mass);
        records[3U * shard + 1U] = 1.0F;
        records[3U * shard + 2U] = value / mass;
    }
    assert(visited == position - first + 1U);
    return strix::attn_core::dense::merge_block_split_component<Math, true>(
        {records.data(), 3U, scan.splits}, 0U, 0.625F);
}

void row_stable_splits() {
    using namespace strix::attn;
    for (unsigned window : {0U, 1024U, 1031U}) {
        for (unsigned position : {0U, 507U, 509U, 1020U, 1085U, 2044U, 16381U, 32765U}) {
            std::array<std::uint32_t, DecodeRowSplit::packed_rows> solo{};
            for (unsigned row = 0U; row < solo.size(); ++row)
                solo[row] = std::bit_cast<std::uint32_t>(split_image(DecodeRowSplit::at(position + row, window),
                                                                    position + row, window));
            for (unsigned width = 1U; width <= 64U; ++width) {
                for (unsigned slot = 0U; slot < width; ++slot) {
                    const unsigned length = std::min({DecodeRowSplit::packed_rows, width - slot, 1U + slot % 8U});
                    const auto continues = [&](unsigned row) {
                        if (row <= slot || row >= slot + length) return false;
                        const unsigned current = position + row - slot;
                        return DecodeRowSplit::at(current, window).shares_key_scan(DecodeRowSplit::at(current - 1U, window));
                    };
                    for (bool pack : {false, true}) {
                        unsigned visited = 0U;
                        for (unsigned row = slot; row < slot + length; ++row) {
                            const unsigned rows = row_split_tile_rows(row, width, pack, continues);
                            if (rows == 0U) continue;
                            assert(row == slot + visited);
                            visited += rows;
                            const auto plan = DecodeRowSplit::at(position + row - slot, window);
                            for (unsigned i = 0U; i < rows; ++i)
                                assert(plan.shares_key_scan(DecodeRowSplit::at(position + row - slot + i, window)));
                        }
                        assert(visited == length);
                    }
                }
            }
            for (unsigned length = 1U; length <= solo.size(); ++length) {
                for (unsigned row = 0U; row < length;) {
                    const auto continues = [&](unsigned next) {
                        return DecodeRowSplit::at(position + next, window).shares_key_scan(
                            DecodeRowSplit::at(position + next - 1U, window));
                    };
                    const unsigned rows = row_split_tile_rows(row, length, true, continues);
                    const auto scan = DecodeRowSplit::at(position + row, window);
                    for (unsigned i = 0U; i < rows; ++i)
                        assert(std::bit_cast<std::uint32_t>(split_image(scan, position + row + i, window)) == solo[row + i]);
                    row += rows;
                }
            }
        }
    }
    assert(DecodeRowSplit::at(510U, 0U).splits == 1U);
    assert(DecodeRowSplit::at(511U, 0U).splits == 4U);
    assert(DecodeRowSplit::at(2047U, 0U).splits == 16U);
    assert(DecodeRowSplit::at(32768U, 1024U).splits == 8U);
    const auto runs_together = [](unsigned row) {
        return DecodeRowSplit::at(2080U + row, 0U).shares_key_scan(DecodeRowSplit::at(2079U + row, 0U));
    };
    assert(row_split_tile_rows(0U, 8U, true, runs_together) == 8U);
    assert(row_split_tile_rows(5U, 8U, true, runs_together) == 0U);
}

void resolver() {
    // The CUDA kernel default (attn_flash.cu wide_decode_lane_tiles) and the profile lever builtin are one value.
    static_assert(strix::serve::kDecodeQueryPackingLevers[0].env == std::string_view{strix::attn_core::kDecodeLaneRows8Env});
    static_assert(strix::serve::kDecodeQueryPackingLevers[0].builtin ==
                  std::string_view{strix::attn_core::kDecodeLaneRows8Default ? "1" : "0"});
    using strix::cuda_core::PreparedDecodeLanes;
    using strix::profile::Name;
    using strix::serve::cuda_decode_lane_layout;
    for (const char* value : std::array<const char*, 4>{nullptr, "0", "1", "invalid"}) {
        const auto env = [value](const char* key) -> const char* {
            return std::string_view(key) == strix::attn_core::kDecodeLaneRows8Env ? value : nullptr;
        };
        assert(cuda_decode_lane_layout(Name::standard, env) == PreparedDecodeLanes::legacy);
        assert(cuda_decode_lane_layout(Name::quality, env) == PreparedDecodeLanes::legacy);
        const auto candidate = value && std::string_view(value) == "1"
            ? PreparedDecodeLanes::packed_queries : PreparedDecodeLanes::four_rows;
        assert(cuda_decode_lane_layout(Name::fast, env) == candidate);
        assert(cuda_decode_lane_layout(Name::turbo, env) == candidate);
        for (const char* split : std::array<const char*, 3>{nullptr, "0", "1"}) {
            const auto both = [&](const char* key) {
                return std::string_view(key) == strix::attn_core::kDecodeStepSplitEnv ? split : env(key);
            };
            const auto exact = strix::serve::resolve_resident_cuda_decode_attention(Name::quality, true, both);
            const auto fast = strix::serve::resolve_resident_cuda_decode_attention(Name::fast, true, both);
            const auto turbo = strix::serve::resolve_resident_cuda_decode_attention(Name::turbo, true, both);
            // Gate v2 passed and the CUDA startup ladder row admits the default: on unless "0" turns it off.
            const bool enabled = !split || std::string_view(split) == "1";
            assert(!exact.row_split && exact.layout == PreparedDecodeLanes::legacy);
            assert(fast.row_split == enabled && turbo.row_split == enabled);
            assert(fast.layout == (enabled ? candidate : PreparedDecodeLanes::four_rows) && turbo.layout == candidate);
            assert(!strix::serve::resolve_resident_cuda_decode_attention(Name::fast, false, both).row_split);
            assert(strix::serve::resolve_resident_cuda_decode_attention(Name::turbo, false, both).layout == candidate);
            strix::profile::process_declines().clear();
            std::ostringstream receipt;
            for (const auto tier : {Name::fast, Name::turbo}) {
                const auto declined = strix::serve::resolve_resident_cuda_decode_attention(tier, false, both,
                                                                                           true, &receipt);
                assert(!declined.row_split && declined.layout == PreparedDecodeLanes::four_rows);
            }
            assert(receipt.str().find("requested=row_split effective=four_rows") != std::string::npos);
            assert(strix::profile::process_declines().snapshot().size() == 1U);
        }
    }
}

// Startup bind: the split is Gate v2 ready in FAST and TURBO and the CUDA startup ladder row (FAST; TURBO inherits the
// FAST cell) makes it the default of the resident CUDA step. Outside that scope (no backend) the ladder rule still
// lowers it as unmeasured; "0" turns it off; STANDARD and QUALITY never run it.
void step_split_startup_default() {
    using strix::profile::Name;
    const strix::profile::Lookup none = [](const char*) -> const char* { return nullptr; };
    const strix::profile::Lookup on = [](const char* key) -> const char* {
        return std::string_view(key) == strix::attn_core::kDecodeStepSplitEnv ? "1" : nullptr;
    };
    const strix::profile::Lookup off = [](const char* key) -> const char* {
        return std::string_view(key) == strix::attn_core::kDecodeStepSplitEnv ? "0" : nullptr;
    };
    for (const auto tier : {Name::fast, Name::turbo}) {
        assert(strix::serve::step_attention_split_candidate(tier, none));
        const auto defaulted = strix::serve::resolve_resident_cuda_decode_attention(tier, true, none);
        assert(defaulted.row_split && defaulted.identity() == strix::serve::kResidentRowSplitIdentity);
        assert(!strix::serve::step_attention_split_candidate(tier, off));
        assert(!strix::serve::resolve_resident_cuda_decode_attention(tier, true, off).row_split);
        strix::profile::Inputs inputs;
        inputs.profile = tier;
        inputs.env = [](const char*) -> const char* { return nullptr; };
        const auto unscoped = strix::profile::resolve(strix::serve::kStepAttentionSplitProfile, inputs);
        const auto* entry = unscoped.find(strix::serve::kStepAttentionSplit);
        assert(entry && entry->value == "0" && entry->ladder.find("unmeasured") != std::string::npos);
        inputs.backend = "cuda";
        const auto scoped = strix::profile::resolve(strix::serve::kStepAttentionSplitProfile, inputs);
        entry = scoped.find(strix::serve::kStepAttentionSplit);
        assert(entry && entry->value == "1" && entry->ladder.find("startup cuda") != std::string::npos);
        const auto bound = strix::serve::resolve_resident_cuda_decode_attention(tier, true, on);
        assert(bound.row_split && bound.identity() == strix::serve::kResidentRowSplitIdentity);
    }
    for (const auto tier : {Name::standard, Name::quality}) {
        assert(!strix::serve::step_attention_split_candidate(tier, on));
        assert(!strix::serve::resolve_resident_cuda_decode_attention(tier, true, on).row_split);
    }
    // Paged K/V admits the same row split as contiguous BF16 (one kernel body), with or without the resident step.
    using strix::kv::Form;
    static_assert(strix::serve::resident_cuda_row_split_kv(Form::bf16, false, false));
    static_assert(strix::serve::resident_cuda_row_split_kv(Form::bf16, true, false));
    static_assert(strix::serve::resident_cuda_row_split_kv(Form::nvfp4_g16_paged, true, false, true));
    static_assert(!strix::serve::resident_cuda_row_split_kv(Form::nvfp4_g16_paged, true, false));
    static_assert(!strix::serve::resident_cuda_row_split_kv(Form::bf16, true, true));
    static_assert(!strix::serve::resident_cuda_row_split_kv(Form::int8_token, true, false));
    static_assert(!strix::serve::resident_cuda_row_split_kv(Form::nvfp4_g16_paged, false, false));
}

// Rows one row-split launch covers: scratch floats / records per row at the
// launch's split bound (the arithmetic of lanes_detail::row_split_slice_rows).
constexpr unsigned split_slice_rows(unsigned mixed_rows, unsigned context, unsigned bound) {
    using Row = strix::attn::DecodeRowSplit;
    constexpr unsigned heads = 24U, dim = 128U;  // the prepared GQA-3 shape (24 query heads, dim 128)
    const auto scratch = Row::workspace_floats(strix::serve::row_split_workspace_rows(mixed_rows),
                                               Row::capacity(context), heads, dim);
    return static_cast<unsigned>(scratch / Row::workspace_floats(1U, bound, heads, dim));
}

constexpr bool one_slice_per_pass() {
    using Row = strix::attn::DecodeRowSplit;
    for (const unsigned rows : {64U, 128U, 384U, 512U, 1024U})
        for (const unsigned context : {4096U, 32768U})
            if (split_slice_rows(rows, context, Row::capacity(context)) < rows ||
                split_slice_rows(rows, context, Row::capacity(1024U)) < rows)
                return false;
    return true;
}

void row_split_scratch_rows() {
    using Row = strix::attn::DecodeRowSplit;
    // The widest mixed pass (wide verify, up to 512 rows) is one launch at the
    // full-context bound and at the sliding-window bound: no serial slices.
    static_assert(one_slice_per_pass());
    static_assert(split_slice_rows(512U, 32768U, Row::capacity(32768U)) == 512U);
    static_assert(split_slice_rows(384U, 32768U, Row::capacity(32768U)) == 384U);
    // Bounds: at least 64 rows; never above the cohort table (the slice cap).
    static_assert(strix::serve::row_split_workspace_rows(1U) == 64U);
    static_assert(strix::serve::row_split_workspace_rows(4096U) == strix::exec::kCohortTableMaxRows);
}

// The decode attention reservation follows the selector chain the CLI and the server both call
// (resident_cuda_row_split_kv -> resolve_resident_cuda_decode_attention -> plan_resident_cuda_decode_attention):
// paged / contiguous, BF16 / NVFP4 (with and without its decode-step candidate), split ON / OFF, packed queries
// ON / OFF, the host-tail and INT8 fallbacks, every tier. Paged K/V never plans request tiles: without the split it
// reserves nothing (TURBO + split 0 + packed queries used to reserve the contiguous request-tile plan).
void decode_attention_cli_request() {
    using strix::attn_core::kDecodeLaneRows8Env;
    using strix::attn_core::kDecodeStepSplitEnv;
    using strix::profile::Name;
    using strix::serve::resident_cuda_decode_attention_requested;
    const auto no = [](const char*) { return static_cast<const char*>(nullptr); };
    const auto off = [](const char*) { return "0"; };
    const auto split = [](const char* key) { return std::string_view(key) == kDecodeStepSplitEnv ? "1" : nullptr; };
    const auto rows = [](const char* key) { return std::string_view(key) == kDecodeLaneRows8Env ? "1" : nullptr; };
    assert(!resident_cuda_decode_attention_requested(Name::fast, no));
    assert(!resident_cuda_decode_attention_requested(Name::turbo, off));
    assert(!resident_cuda_decode_attention_requested(Name::quality, split));
    assert(!resident_cuda_decode_attention_requested(Name::quality, rows));
    assert(!resident_cuda_decode_attention_requested(Name::standard, split));
    assert(resident_cuda_decode_attention_requested(Name::fast, split));
    assert(resident_cuda_decode_attention_requested(Name::turbo, rows));
}

void decode_attention_workspace_plan() {
    using strix::cuda_core::PreparedDecodeLanes;
    using strix::kv::Form;
    using strix::profile::Name;
    using strix::serve::ResidentCudaAttentionWorkspace;
    using Row = strix::attn::DecodeRowSplit;
    constexpr unsigned heads = 24U, dim = 128U;
    struct Kv {
        Form form;
        bool paged, host_tail, candidate;
    };
    constexpr std::array<Kv, 8> kvs{{
        {Form::bf16, false, false, false}, {Form::bf16, true, false, false}, {Form::bf16, true, false, true},
        {Form::nvfp4_g16_paged, true, false, false}, {Form::nvfp4_g16_paged, true, false, true},
        {Form::bf16, false, true, false}, {Form::bf16, true, true, true}, {Form::int8_token, true, false, true},
    }};
    unsigned paged_packed_unsplit = 0U, contiguous_packed_unsplit = 0U, split_cells = 0U;
    for (const auto& kv : kvs) {
        const bool supported = strix::serve::resident_cuda_row_split_kv(kv.form, kv.paged, kv.host_tail, kv.candidate);
        for (const auto tier : {Name::standard, Name::quality, Name::fast, Name::turbo}) {
            for (const char* split : std::array<const char*, 3>{nullptr, "0", "1"}) {
                for (const char* rows8 : std::array<const char*, 2>{"0", "1"}) {
                    const strix::profile::Lookup env = [&](const char* key) -> const char* {
                        const std::string_view name(key);
                        if (name == strix::attn_core::kDecodeStepSplitEnv) return split;
                        return name == strix::attn_core::kDecodeLaneRows8Env ? rows8 : nullptr;
                    };
                    const auto choice = strix::serve::resolve_resident_cuda_decode_attention(tier, supported, env);
                    for (const unsigned context : {300U, 1100U, 4096U}) {
                        const auto plan = strix::serve::plan_resident_cuda_decode_attention(supported, kv.paged, choice,
                                                                                            1U, context);
                        if (!supported) {
                            assert(plan.workspace == ResidentCudaAttentionWorkspace::none && plan.bytes(heads, dim) == 0U);
                            assert(!choice.row_split);
                            continue;
                        }
                        if (choice.row_split) {
                            ++split_cells;
                            assert(plan.workspace == ResidentCudaAttentionWorkspace::row_split && !plan.request_planning());
                            assert(plan.rows == 64U && plan.splits == Row::capacity(context));
                            assert(plan.bytes(heads, dim) == Row::workspace_floats(64U, Row::capacity(context), heads, dim) *
                                                                 sizeof(float));
                            continue;
                        }
                        const bool packed = choice.layout == PreparedDecodeLanes::packed_queries;
                        if (kv.paged) {
                            paged_packed_unsplit += packed ? 1U : 0U;
                            assert(plan.workspace == ResidentCudaAttentionWorkspace::none && !plan.request_planning());
                            assert(plan.bytes(heads, dim) == 0U);
                        } else if (packed) {
                            ++contiguous_packed_unsplit;
                            assert(plan.request_planning() && plan.bytes(heads, dim) ==
                                   std::size_t{strix::exec::kCohortTableMaxRows} * sizeof(strix::attn::DecodeRequestTile));
                        } else {
                            assert(plan.workspace == ResidentCudaAttentionWorkspace::none);
                        }
                    }
                }
            }
        }
    }
    // TURBO + split 0 + packed queries: three paged rows (BF16, BF16 with candidate, NVFP4 with candidate) x 3 contexts
    // reserve nothing; the contiguous BF16 row keeps its request-tile plan. FAST declines packed without the split.
    assert(paged_packed_unsplit == 9U && contiguous_packed_unsplit == 3U && split_cells != 0U);
    // Literal reservation bytes (Inkling 2 Mini attention: 24 query heads, width 128): one decode row, 64 scratch rows.
    constexpr strix::serve::ResidentCudaDecodeAttention split_on{PreparedDecodeLanes::packed_queries, true};
    constexpr strix::serve::ResidentCudaDecodeAttention split_off{PreparedDecodeLanes::packed_queries, false};
    static_assert(strix::serve::plan_resident_cuda_decode_attention(true, true, split_on, 1U, 300U).bytes(heads, dim) ==
                  798720U);
    static_assert(strix::serve::plan_resident_cuda_decode_attention(true, true, split_on, 1U, 1100U).bytes(heads, dim) ==
                  6389760U);
    static_assert(strix::serve::plan_resident_cuda_decode_attention(true, true, split_off, 1U, 1100U).bytes(heads, dim) ==
                  0U);
    static_assert(strix::serve::plan_resident_cuda_decode_attention(true, false, split_off, 1U, 1100U).bytes(heads, dim) ==
                  8192U);
    // The plan never changes the selected identity: the receipt names what the selector resolved.
    assert(split_off.identity() == "decode-gqa3-m16-m32-strided@4");
}

// Paged FP8 KV in the decode row split (kv-e4m3-e8m0-g32-token-rows-v1). Shape: the row split reads exactly the paged
// forms whose 8-column pieces decode into its BF16 tile (BF16, scaled FP8, paged16 NVFP4), one predicate for the
// admission, the launch switch and the resident binder. Bytes: an Inkling CUDA row (8 KV heads x 128) is 1024 E4M3
// codes + 32 E8M0 scales = 1056 bytes per plane (BF16 2048), 2112 per token for K and V (BF16 4096), so one KV byte
// budget holds 4096 / 2112 = 1.94x the slots. Capabilities: the Inkling CUDA row lists fp8 with the scaled identity and
// the KV word resolves to it in FAST and TURBO; the unit-scale variant stays linear only. Identity: the resident binder
// takes the row split only under the resident decode step's attention member (no default moves), and the route identity is
// the row split's; the KV form identity travels in the strix-kv receipt.
void fp8_paged_row_split() {
    namespace rows = strix::attn::kv_grouped_rows;
    namespace forms = strix::session::kv_forms;
    namespace kvp = strix::session::kv_precision;
    using strix::kv::Form;
    using strix::profile::Name;
    using strix::serve::resident_cuda_row_split_kv;

    // Shape.
    static_assert(rows::row_split_paged_form(Form::bf16));
    static_assert(rows::row_split_paged_form(Form::e4m3_e8m0_g32));
    static_assert(rows::row_split_paged_form(Form::nvfp4_g16_paged));
    static_assert(!rows::row_split_paged_form(Form::int8_token));
    static_assert(!rows::row_split_paged_form(Form::int4_g16));
    static_assert(!rows::row_split_paged_form(Form::nvfp4_g16_row));
    for (const auto form : {Form::bf16, Form::e4m3_e8m0_g32, Form::nvfp4_g16_paged})
        assert(rows::supported(form));
    static_assert(rows::Row<Form::e4m3_e8m0_g32>::group == 32U && 128U % rows::Row<Form::e4m3_e8m0_g32>::group == 0U);
    static_assert(rows::Row<Form::e4m3_e8m0_g32>::group % 8U == 0U, "an 8-column tile piece reads one scale");
    static_assert(resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, true, false, true));
    static_assert(!resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, true, false));        // no explicit request
    static_assert(!resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, false, false, true));  // contiguous FP8: no lane reader
    static_assert(!resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, true, true, true));    // host tail

    // Bytes.
    constexpr unsigned kv_heads = 8U, dim = 128U;
    const rows::Row<Form::e4m3_e8m0_g32> fp8{kv_heads, dim};
    const rows::Row<Form::bf16> bf16{kv_heads, dim};
    assert(fp8.bytes() == 1056U && bf16.bytes() == 2048U);
    assert(rows::stride(Form::e4m3_e8m0_g32, kv_heads * dim, dim) == fp8.bytes());
    assert(strix::kv::bytes_per_token(Form::e4m3_e8m0_g32, {kv_heads, dim}) == 2112U);
    assert(strix::kv::bytes_per_token(Form::bf16, {kv_heads, dim}) == 4096U);
    static_assert(rows::page_rows_for(Form::e4m3_e8m0_g32) == rows::page_rows_for(Form::bf16));

    // Capabilities.
    const auto& cuda = forms::row(forms::Engine::inkling, forms::Backend::cuda);
    const auto caps = forms::caps(cuda);
    assert(caps.supports(kvp::Precision::fp8) && caps.supports(kvp::Precision::bf16) &&
           caps.supports(kvp::Precision::nvfp4));
    assert(cuda.fp8_form == std::string_view(rows::Fp8::identity));
    kvp::Request request;
    request.value = kvp::Precision::fp8;
    request.spelling = "--kv";
    for (const auto tier : {Name::fast, Name::turbo}) {
        const auto paged = forms::resolve(forms::Engine::inkling, forms::Backend::cuda, tier, request, true);
        assert(paged.precision == kvp::Precision::fp8 && paged.form == rows::Fp8::identity);
        assert(strix::serve::resident_kv_writer(paged) == strix::kv::Writer::standard);
        bool refused = false;
        try {
            static_cast<void>(forms::resolve_variant(forms::Engine::inkling, forms::Backend::cuda, tier, "fp8-e4m3", true));
        } catch (const kvp::RequestError&) {
            refused = true;
        }
        assert(refused);  // unit-scale E4M3 never reaches a page
    }

    // Identity.
    const strix::profile::Lookup none = [](const char*) -> const char* { return nullptr; };
    for (const auto tier : {Name::fast, Name::turbo}) {
        const auto explicit_split = strix::serve::resolve_resident_cuda_decode_attention(
            tier, resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, true, false, true), none, true);
        assert(explicit_split.row_split && explicit_split.identity() == strix::serve::kResidentRowSplitIdentity);
        const auto incumbent = strix::serve::resolve_resident_cuda_decode_attention(
            tier, resident_cuda_row_split_kv(Form::e4m3_e8m0_g32, true, false), none);
        assert(!incumbent.row_split);
    }
    std::puts("paged FP8 row split: shape, bytes, capabilities and identity PASS");
}

}  // namespace

int main() {
    fp8_paged_row_split();
    step_split_startup_default();
    decode_attention_cli_request();
    decode_attention_workspace_plan();
    query_panels();
    sliding_split_rows();
    windows();
    plans();
    mixed_length_eager_visit();
    split_sink();
    row_stable_splits();
    resolver();
    row_split_scratch_rows();
    std::puts("decode lane panels, sliding shards, window partitions, plan, strided coverage, row-stable split/fold and profile PASS");
}
