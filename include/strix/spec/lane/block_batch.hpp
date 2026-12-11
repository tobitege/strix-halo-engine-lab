#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// A proposal block stays whole inside a physical pass, independently of how
// many rows the target will later verify from each block.
[[nodiscard]] constexpr unsigned block_batch_capacity(unsigned slots, unsigned rows, unsigned block) noexcept {
    return block == 0U ? 0U : std::min(slots, std::max(rows / block, 1U));
}

template <class Lane, class Forward>
void for_each_block_batch(std::span<const Lane> lanes, unsigned capacity, Forward forward) {
    if (capacity == 0U && !lanes.empty()) throw std::invalid_argument("empty draft batch capacity");
    for (std::size_t first = 0; first < lanes.size();) {
        const auto count = std::min<std::size_t>(lanes.size() - first, capacity);
        forward(lanes.subspan(first, count), first);
        first += count;
    }
}

struct LaneTapRange {
    unsigned begin, end;
};

struct LaneTapSlice {
    std::size_t lane;
    unsigned first, rows, offset;
};

// Pack newly committed rows by lane. The callback projects the packed rows
// together and stores each slice at its original positions.
template <class Forward>
void for_each_tap_batch(std::span<const LaneTapRange> lanes, unsigned capacity, Forward forward) {
    if (capacity == 0U) throw std::invalid_argument("empty draft tap capacity");
    std::vector<LaneTapSlice> slices;
    slices.reserve(lanes.size());
    unsigned rows = 0U;
    for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
        const auto [begin, end] = lanes[lane];
        for (auto first = begin; first < end;) {
            const auto take = std::min(capacity - rows, end - first);
            slices.push_back({lane, first, take, rows});
            first += take;
            rows += take;
            if (rows == capacity) {
                forward(std::span<const LaneTapSlice>(slices), rows);
                slices.clear();
                rows = 0U;
            }
        }
    }
    if (rows != 0U) forward(std::span<const LaneTapSlice>(slices), rows);
}

struct LaneDraftOffer {
    std::vector<std::uint32_t> ids;
    std::vector<double> probability;
};

}  // namespace strix::spec
