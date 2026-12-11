#pragma once

#include "serve/resident_upload.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/paged_attention_metadata.hpp"

#include <optional>

namespace strix::serve {
class ResidentPagedAttention {
public:
    struct Lanes {
        std::span<const attn::kv_grouped_rows::Lane> host;
        attn::kv_grouped_rows::DeviceLaneBlock device{};
    };

    void clear() noexcept { step_.clear(); uploaded_ = false; }
    [[nodiscard]] const PagedAttentionMetadata& step() const noexcept { return step_; }

    template <class Group>
    void prepare(std::span<const Group> groups, AttentionPhase phase, bool pack, unsigned max_rows,
                 device::native::Stream stream) {
        clear();
        if (!enabled_ || !step_.build(groups, phase) || !pack) return;
        namespace address = attn::kv_grouped_rows;
        const auto& plan = groups.front().state->plan();
        const auto geometries = plan.page_groups();
        for (std::size_t cache = 0; cache < geometries.size(); ++cache) {
            unsigned window = 0U;
            bool wrapped = false;
            for (const auto visit : plan.visits()) {
                const auto& layout = plan.visit(visit);
                if (layout.page_group != cache) continue;
                window = std::max(window, layout.window);
                wrapped = wrapped || layout.kv.ring != 0U;
            }
            if (!address::valid_lanes(step_.lanes(cache), geometries[cache].slots, wrapped, window)) return;
        }
        const auto all = step_.write_slots();
        if (all.size() > UINT32_MAX) throw std::invalid_argument("paged attention metadata is too large");
        const auto capacity = all.size() / step_.rows() * max_rows;
        if (all.size() > capacity || (device_ && all.size() > device_->span().size())) return;
        if (!device_) device_.emplace(capacity);
        if (!upload_) upload_.emplace(capacity, stream);
        upload_->publish(all, device_->data());
        uploaded_ = true;
    }

    // Both backends take the same lane sequence. When metadata could not be
    // uploaded, assemble it from the visit's page binding for eager attention.
    template <class Group, class PagesOf>
    [[nodiscard]] Lanes lanes_for(std::span<const Group> groups, std::size_t cache, unsigned first,
                                  unsigned rows, bool one_row_body, bool eager, PagesOf pages_of) {
        if (rows < 2U || groups.empty()) return {};
        const auto pages = pages_of(groups.front());
        if (!pages) return {};
        Lanes result{{}, {nullptr, pages.key_offset, pages.value_offset, 0U, rows}};
        if (uploaded_ && cache < step_.write_slots().size() / step_.rows() &&
            first <= step_.rows() && rows <= step_.rows() - first) {
            result.host = step_.lanes(cache).subspan(first, rows);
            result.device.lanes = device_->data() + cache * step_.rows() + first;
            return result;
        }
        if (!eager || (!one_row_body && !std::ranges::all_of(groups, [](const auto& group) { return group.chunk.rows == 1U; })))
            return {};
        scratch_.clear();
        for (const auto& group : groups)
            for (unsigned row = 0; row < group.chunk.rows; ++row)
                scratch_.push_back({pages_of(group), group.chunk.first_position + row});
        result.host = scratch_;
        return result;
    }

private:
    bool enabled_ = env_flag_default_on("STRIX_PAGED_ATTN_METADATA");
    bool uploaded_ = false;
    PagedAttentionMetadata step_;
    std::vector<attn::kv_grouped_rows::Lane> scratch_;
    std::optional<device::native::Buffer<attn::kv_grouped_rows::Lane>> device_;
    std::optional<ResidentUpload<attn::kv_grouped_rows::Lane>> upload_;
};

}  // namespace strix::serve
