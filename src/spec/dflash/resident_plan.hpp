#pragma once

#include "attn_core/masks.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/lane/block_batch.hpp"
#include "strix/spec/target_tap.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec::dflash {

// Launch geometry of the BF16 resident policy shared by CUDA and HIP.
class ResidentPlan {
public:
    static constexpr unsigned head_dim = 128U;
    static constexpr unsigned max_context_chunk = 256U;
    // Supported GQA query-heads-per-KV-head ratios for the resident BF16 attention kernels
    // (4: Inkling2 32Q/8KV; 8: Qwen4 16Q/2KV).
    [[nodiscard]] static constexpr bool supports_group(unsigned g) noexcept {
        return g == 4U || g == 8U;
    }
    // Lanes per launch of the block K/V store and flash, and slices per tap launch (TapBlock::capacity).
    static constexpr unsigned lane_band = attn::lanes::kMaxPreparedBf16BlockLanes;

    // `context_rows` (0 = the incumbent max_context_chunk) widens the context pass up to the target's dense rows
    // (profile::drafter::context_rows: FAST / TURBO, explicit). The context workspaces are sized from the result.
    ResidentPlan(const Config& c, unsigned head_vocab, unsigned dense_rows, unsigned candidate_limit,
                 bool query_window, unsigned context_rows = 0U)
        : block(c.block), window(c.window),
          group(c.kv_heads != 0U && c.heads % c.kv_heads == 0U ? c.heads / c.kv_heads : 0U),
          row_window(query_window || c.window == 1U) {
        constexpr auto max = std::numeric_limits<unsigned>::max();
        context_chunk = std::min(std::max(max_context_chunk, context_rows), dense_rows);
        if (block < 2U || block > dense_rows || window == 0U || window > max - block ||
            c.head_dim != head_dim || c.kv_heads == 0U || c.heads == 0U || c.heads % c.kv_heads != 0U ||
            !supports_group(group) ||
            c.heads > max / head_dim || c.heads > max / std::max(block, context_chunk) || c.embed_scale != 1.0F)
            throw std::invalid_argument("DFlash device drafter: unsupported block, window or head geometry");
        if (!c.hidden || !c.intermediate || !c.layers || c.target_layers.empty() ||
            c.target_layers.size() > max / c.hidden / context_chunk ||
            (c.conv_taps && (!c.conv_group || c.hidden % c.conv_group)))
            throw std::invalid_argument("DFlash device drafter: unsupported tap or convolution geometry");
        const std::uint64_t groups = c.conv_groups();
        if (groups != 0U && c.conv_taps > max / 2U / groups)
            throw std::invalid_argument("DFlash device drafter: convolution projection is too wide");
        if (!head_vocab || head_vocab > c.vocab || (c.selector_rank &&
            (!c.selector_top_k || c.selector_top_k > head_vocab || c.selector_top_k > candidate_limit)))
            throw std::invalid_argument("DFlash device drafter: unsupported candidate vocabulary or top-k");

        query_width = c.heads * head_dim;
        kv_width = c.kv_heads * head_dim;
        delta_width = static_cast<unsigned>(2U * groups * c.conv_taps);
        top_k = c.selector_rank ? c.selector_top_k : 1U;
    }

    // The drafter's side of the target tap contract (strix/spec/target_tap.hpp): its tap layers in concatenation
    // order and its row width. The tap point is the adapter's own plane unless the binding declares another.
    [[nodiscard]] static TargetTapContract tap_contract(const Config& c,
                                                        TargetTapPoint point = TargetTapPoint::adapter_plane) {
        return {point, c.hidden, 1U, c.target_layers};
    }

    [[nodiscard]] unsigned max_drafts() const { return block - 1U; }
    [[nodiscard]] unsigned ring_slots() const { return window + block; }
    // Dynamic block rows B the split-half attention admits: 4 and 8 are one 8-query half tile, 16 is two.
    [[nodiscard]] static constexpr bool half_tile_block(unsigned rows) noexcept {
        return rows == 4U || rows == 8U || rows == 16U;
    }
    // The anchored attention API counts preceding keys, while the row window
    // includes the query position. Window 1 must use the row-window API.
    [[nodiscard]] unsigned attention_window() const { return row_window ? window : window - 1U; }

    [[nodiscard]] attn_core::mask::Range context_append(unsigned projected, unsigned end) const {
        if (projected > end || end > std::numeric_limits<unsigned>::max() - block)
            throw std::invalid_argument("invalid committed DFlash context frontier");
        const auto live = attn_core::mask::block_row_range(end, block, 0U, window);
        return {std::max(projected, live.begin), end};
    }

    const unsigned block, window, group;
    // Block K/V store + flash launches of one drafter layer over `lanes` lanes (device_ops::attend_blocks).
    [[nodiscard]] static constexpr unsigned attention_launches(std::size_t lanes) noexcept {
        return 2U * attn::lanes::launch_count(lanes, lane_band);
    }

    // One context projection pass of a round: packed rows and the tap launches each per-layer store issues.
    struct ContextPass {
        unsigned rows = 0U, slices = 0U, tap_launches = 0U;
    };
    // The passes the lanes' newly committed tap ranges take (for_each_tap_batch with `capacity`, the effective
    // context chunk; 0 = context_chunk), each split into tap launches of lane_band slices.
    [[nodiscard]] std::vector<ContextPass> context_passes(std::span<const LaneTapRange> ranges,
                                                          unsigned capacity = 0U) const {
        std::vector<ContextPass> passes;
        for_each_tap_batch(ranges, capacity ? capacity : context_chunk, [&](auto slices, unsigned rows) {
            const auto count = static_cast<unsigned>(slices.size());
            passes.push_back({rows, count, attn::lanes::launch_count(count, lane_band)});
        });
        return passes;
    }

    const bool row_window;
    unsigned query_width, kv_width, delta_width, top_k, context_chunk;
};

}  // namespace strix::spec::dflash
