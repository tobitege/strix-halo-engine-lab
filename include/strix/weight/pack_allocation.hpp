#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace strix::weight {

struct PackAllocationCost {
    std::uint64_t bytes;
    double error;
};

struct PackAllocation {
    std::vector<std::size_t> choices;
    std::uint64_t native_bytes{}, bytes{};
};

// Each group starts at its native option (index zero, error zero). Move the group
// with the least increase in error per byte saved until the budget is met or no
// smaller option remains. Alternate widths can be skipped. Groups and their
// options are ordered by the caller for reproducible tie-breaking.
inline PackAllocation allocate_pack_bits(std::span<const std::vector<PackAllocationCost>> groups,
                                         std::uint64_t budget) {
    struct Move {
        double cost;
        std::size_t group, option;
        bool operator>(const Move& other) const {
            return std::tie(cost, group, option) > std::tie(other.cost, other.group, other.option);
        }
    };
    std::priority_queue<Move, std::vector<Move>, std::greater<>> moves;
    PackAllocation result;
    result.choices.resize(groups.size());
    const auto queue_moves = [&](std::size_t g) {
        const auto& options = groups[g];
        const auto current = options[result.choices[g]];
        Move best{std::numeric_limits<double>::infinity(), g, 0};
        for (std::size_t i = 1; i < options.size(); ++i) {
            const auto next = options[i];
            if (next.bytes < current.bytes) {
                const auto saved = static_cast<double>(current.bytes - next.bytes);
                const Move candidate{std::max(0.0, next.error - current.error) / saved, g, i};
                if (best > candidate) best = candidate;
            }
        }
        if (best.option != 0) moves.push(best);
    };
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& options = groups[g];
        if (options.empty() || options.front().error != 0.0)
            throw std::invalid_argument("allocation group has no native option");
        for (const auto& option : options)
            if (!option.bytes || !std::isfinite(option.error) || option.error < 0.0)
                throw std::invalid_argument("invalid allocation cost");
        if (options.front().bytes > std::numeric_limits<std::uint64_t>::max() - result.native_bytes)
            throw std::invalid_argument("allocation byte count overflow");
        result.native_bytes += options.front().bytes;
        queue_moves(g);
    }
    result.bytes = result.native_bytes;
    while (result.bytes > budget && !moves.empty()) {
        const auto move = moves.top();
        moves.pop();
        const auto& options = groups[move.group];
        auto& current = result.choices[move.group];
        result.bytes -= options[current].bytes - options[move.option].bytes;
        current = move.option;
        queue_moves(move.group);
    }
    return result;
}

}  // namespace strix::weight
