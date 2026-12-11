#pragma once

#include "strix/attn/kv_grouped_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strix::serve {

// Positions and sequence boundaries are shared by all KV cache groups. The
// group tables and physical write slots are shared by all layers in that group.
enum class AttentionPhase : std::uint8_t { decode, verify, prefill };

class PagedAttentionMetadata {
public:
    void clear() noexcept {
        sequence_lengths_.clear();
        query_offsets_.clear();
        phases_.clear();
        page_tables_.clear();
        write_slots_.clear();
        prefill_rows_ = 0U;
    }

    // Run after the session has mapped all appends. The allocator keeps the
    // published device table and the mapped pages alive through retirement.
    // Mixed batches may supply one phase per sequence in the original order.
    template <class Group>
    bool build(std::span<const Group> groups, AttentionPhase phase,
               std::span<const AttentionPhase> phases = {}) {
        clear();
        if (groups.empty() || (!phases.empty() && phases.size() != groups.size()) ||
            !groups.front().state || !groups.front().state->plan().paged()) return false;
        const auto& plan = groups.front().state->plan();
        const auto geometry = plan.page_groups();
        if (geometry.empty()) return false;
        query_offsets_.push_back(0U);
        for (const auto& group : groups) {
            const auto [first, count] = group.chunk;
            if (!group.state || count == 0U || first > UINT32_MAX - count ||
                rows() > UINT32_MAX - count || !group.state->plan().paged() ||
                group.state->plan().page_groups().size() != geometry.size()) return decline();
            sequence_lengths_.push_back(first + count);
            const auto group_phase = phases.empty() ? phase : phases[phases_.size()];
            phases_.push_back(group_phase == AttentionPhase::verify && count == 1U ? AttentionPhase::decode : group_phase);
            if (group_phase == AttentionPhase::prefill) prefill_rows_ += count;
            query_offsets_.push_back(rows() + count);
        }
        if (rows() > write_slots_.max_size() / geometry.size() ||
            groups.size() > page_tables_.max_size() / geometry.size()) return decline();
        write_slots_.reserve(geometry.size() * rows());
        page_tables_.reserve(geometry.size() * groups.size());
        for (std::size_t cache = 0; cache < geometry.size(); ++cache) {
            const auto& geom = geometry[cache];
            for (std::size_t seq = 0; seq < groups.size(); ++seq) {
                const auto& group = groups[seq];
                const auto& peer = group.state->plan().page_groups()[cache];
                if (peer.slots != geom.slots || peer.block_bytes != geom.block_bytes ||
                    peer.block_rows != geom.block_rows) return decline();
                const auto [device, host] = group.state->paged_attention_table(cache);
                const unsigned end = sequence_lengths_[seq];
                const unsigned first = group.chunk.first_position;
                if (geom.slots == 0U || geom.block_rows == 0U) return decline();
                const auto blocks = 1U + (std::min(end, geom.slots) - 1U) / geom.block_rows;
                if (!device || host.size() < blocks) return decline();
                const attn::kv_grouped_rows::Pages pages{device, 0U, 0U,
                    affine_prefix(host.first(blocks), geom.block_bytes), geom.block_rows};
                page_tables_.push_back(pages);
                for (unsigned position = first; position != end; ++position) {
                    const unsigned slot = position % geom.slots;
                    const auto page = host[slot / geom.block_rows];
                    if (page == 0U) return decline();
                    write_slots_.push_back({pages, position, slot % geom.block_rows, page});
                }
            }
        }
        return true;
    }

    [[nodiscard]] unsigned rows() const noexcept { return query_offsets_.empty() ? 0U : query_offsets_.back(); }
    [[nodiscard]] unsigned prefill_rows() const noexcept { return prefill_rows_; }
    [[nodiscard]] unsigned decode_rows() const noexcept { return rows() - prefill_rows_; }
    [[nodiscard]] unsigned query_offset(std::size_t seq) const { return query_offsets_.at(seq); }
    [[nodiscard]] std::span<const unsigned> query_offsets() const noexcept { return query_offsets_; }
    [[nodiscard]] std::span<const unsigned> sequence_lengths() const noexcept { return sequence_lengths_; }
    [[nodiscard]] std::span<const AttentionPhase> phases() const noexcept { return phases_; }
    [[nodiscard]] std::span<const attn::kv_grouped_rows::Lane> write_slots() const noexcept { return write_slots_; }
    [[nodiscard]] std::span<const attn::kv_grouped_rows::Lane> lanes(std::size_t cache) const {
        return write_slots().subspan(cache * rows(), rows());
    }

    [[nodiscard]] attn::kv_grouped_rows::Pages bind(std::size_t cache, std::size_t seq,
                                                   attn::kv_grouped_rows::Pages visit) const {
        const auto& pages = page_tables_.at(cache * sequence_lengths_.size() + seq);
        if (pages.blocks == visit.blocks) visit.affine = pages.affine;
        return visit;
    }

private:
    static attn::kv_grouped_rows::PageRun affine_prefix(std::span<const std::uintptr_t> pages, std::uint64_t stride) {
        if (pages.front() == 0U || stride == 0U || stride > UINT32_MAX) return {};
        const auto step = static_cast<std::uintptr_t>(stride);
        auto previous = pages.front();
        unsigned count = 1U;
        for (const auto next : pages.subspan(1U)) {
            if (previous > std::numeric_limits<std::uintptr_t>::max() - step || next != previous + step) break;
            previous = next;
            ++count;
        }
        return {pages.front(), static_cast<unsigned>(stride), count};
    }

    bool decline() noexcept { clear(); return false; }

    unsigned prefill_rows_{};
    std::vector<unsigned> sequence_lengths_;
    std::vector<unsigned> query_offsets_;
    std::vector<AttentionPhase> phases_;
    std::vector<attn::kv_grouped_rows::Pages> page_tables_;
    std::vector<attn::kv_grouped_rows::Lane> write_slots_;
};

}  // namespace strix::serve
