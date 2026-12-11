#pragma once

#include "strix/pair/partition.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::pair {

// Device kernels see a rank within their group. The order in ranks[] is
// significant: it determines weight ownership and floating-point fold order.
struct TpBinding {
    std::uint32_t rank, world;
    std::uint32_t layer_begin, layer_end;
    bool grouped, head;
    bool operator==(const TpBinding&) const = default;
};

inline void check_tp_stage(const TpBinding& stage, std::uint32_t layers, std::uint32_t reference_world) {
    if (!stage.grouped || stage.world != reference_world || stage.rank >= stage.world ||
        stage.layer_begin >= stage.layer_end || stage.layer_end > layers ||
        (stage.head ? stage.layer_begin == 0U || stage.layer_end != layers
                    : stage.layer_begin != 0U || stage.layer_end == layers))
        throw std::invalid_argument("grouped TP stage has an incompatible rank, width or layer range");
}

inline void check_tp_step(const TpBinding* requested, const TpBinding& resident,
                          std::size_t rows, std::size_t width, std::size_t seam_elements) {
    if (resident.grouped != (requested != nullptr) ||
        (requested && (*requested != resident || rows == 0U || width == 0U ||
                       seam_elements / width != rows || seam_elements % width != 0U)))
        throw std::invalid_argument("TP step does not match the resident stage or seam buffer");
}

// For launchers with an explicit layer cut and ranks numbered in group order.
// A resolver that already has a Partition can bind its groups directly.
[[nodiscard]] inline partition::Partition tp_cut(std::uint32_t cut, std::uint32_t layers, std::uint32_t reference_world) {
    std::vector<std::uint32_t> front(reference_world), tail(reference_world);
    std::iota(front.begin(), front.end(), 0U);
    std::iota(tail.begin(), tail.end(), reference_world);
    partition::Partition plan;
    plan.form = partition::Form::grouped;
    plan.admissible = true;
    plan.groups = {{0U, cut, std::move(front)}, {cut, layers, std::move(tail)}};
    plan.head_rank = reference_world;
    plan.state = partition::StateOwner::layer_owner;
    return plan;
}

[[nodiscard]] inline TpBinding bind_tp(const partition::Partition& plan, std::uint32_t global_rank,
                                       std::uint32_t layers, std::uint32_t reference_world) {
    const bool grouped = plan.form == partition::Form::grouped;
    if (!plan.admissible || !plan.exact || reference_world == 0U ||
        (!grouped && plan.form != partition::Form::tensor) || plan.groups.size() != (grouped ? 2U : 1U))
        throw std::invalid_argument("TP binding needs an exact tensor group or two exact layer groups");

    std::vector<std::uint32_t> seen;
    std::uint32_t next_layer = 0;
    TpBinding local{};
    for (const auto& group : plan.groups) {
        if (group.layer_begin != next_layer || group.layer_end <= next_layer || group.layer_end > layers ||
            group.ranks.size() != reference_world)
            throw std::invalid_argument("TP groups must cover adjacent layers at the reference TP width");
        for (std::uint32_t rank = 0; rank < reference_world; ++rank) {
            const auto member = group.ranks[rank];
            if (std::ranges::find(seen, member) != seen.end())
                throw std::invalid_argument("TP groups repeat a rank");
            seen.push_back(member);
            if (member == global_rank)
                local = {rank, reference_world, group.layer_begin, group.layer_end, grouped, group.layer_end == layers};
        }
        next_layer = group.layer_end;
    }
    if (local.world == 0U || next_layer != layers || plan.head_rank != plan.groups.back().ranks.front())
        throw std::invalid_argument("TP binding needs the requested rank, full layer coverage and the final group leader");
    return local;
}

}  // namespace strix::pair
