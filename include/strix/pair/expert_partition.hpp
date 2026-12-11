#pragma once

#include "strix/pair/expert_residency.hpp"

#include <array>
#include <limits>
#include <numeric>

namespace strix::pair::experts {

struct ExpertTraffic {
    std::uint64_t batches = 0;  // batches in which this expert was used at least once
    std::uint64_t slots = 0;    // routed token/expert pairs, including repeated uses within a batch
};

// One layer's calibration window. Feed committed routing batches once (replicated ranks see
// the same batch); use a new window for a different workload shape or row grouping.
class RouteStats {
public:
    explicit RouteStats(std::uint32_t experts) : traffic_(experts), seen_(experts, 0) {
        if (experts == 0U) throw std::invalid_argument("expert traffic: empty bank");
    }

    void observe(std::span<const std::uint32_t> ids) {
        if (ids.size() > std::numeric_limits<std::uint64_t>::max() - slots_)
            throw std::overflow_error("expert traffic: slot count overflow");
        for (auto id : ids)
            if (id >= traffic_.size()) throw std::out_of_range("expert traffic: id outside the bank");
        std::fill(seen_.begin(), seen_.end(), false);
        for (auto id : ids) {
            ++traffic_[id].slots;
            if (!seen_[id]) ++traffic_[id].batches;
            seen_[id] = true;
        }
        slots_ += ids.size();
    }

    [[nodiscard]] std::span<const ExpertTraffic> traffic() const noexcept { return traffic_; }

private:
    std::vector<ExpertTraffic> traffic_;
    std::vector<bool> seen_;
    std::uint64_t slots_ = 0;
};

struct ExpertCost {
    double batch_us = 0.;  // weight reads / setup per active expert per batch
    double slot_us = 0.;   // incremental expert compute per routed row
};

struct ExpertPartition {
    std::vector<std::uint32_t> owner;  // logical id -> resident rank, consumed by the loader and dispatch
    std::array<double, 2> baseline_us{};
    std::array<double, 2> planned_us{};
};

// Startup control exchange before loading weights. The model handshake already
// agrees the expert count and layer order. Both ranks refuse if their maps differ.
template<class Exchange>
void agree_expert_partition(const ExpertPartition& plan, Exchange&& exchange) {
    std::vector<std::uint32_t> peer(plan.owner.size());
    exchange(std::as_bytes(std::span(plan.owner)), std::as_writable_bytes(std::span(peer)));
    if (peer != plan.owner) throw std::runtime_error("expert partition: pair disagrees on weight ownership");
}

// Both ranks use the same calibration and costs at load. Preserve the incumbent number
// of resident experts per rank, so fixed-size expert tensors fit the same memory budget.
// Place heavy experts first, then retain the incumbent if the projected barrier does
// not improve. Rates and traffic describe the targeted regime, including row grouping.
[[nodiscard]] inline ExpertPartition balance_partition(const Residency& baseline, std::span<const ExpertTraffic> traffic,
                                                       const std::array<ExpertCost, 2>& cost) {
    if (baseline.ranks() != 2U || traffic.size() != baseline.experts())
        throw std::invalid_argument("expert partition: need a pair and traffic for every expert");
    for (const auto& rate : cost)
        if (!std::isfinite(rate.batch_us) || !std::isfinite(rate.slot_us) || rate.batch_us < 0. || rate.slot_us < 0. ||
            (rate.batch_us == 0. && rate.slot_us == 0.))
            throw std::invalid_argument("expert partition: invalid measured cost");

    ExpertPartition plan;
    plan.owner.resize(traffic.size());
    std::vector<std::array<double, 2>> work(traffic.size());
    std::array<double, 2> full_us{};
    for (std::uint32_t id = 0; id < baseline.experts(); ++id) {
        if (traffic[id].batches > traffic[id].slots || (traffic[id].slots > 0U && traffic[id].batches == 0U))
            throw std::invalid_argument("expert partition: invalid batch and slot counts");
        for (std::size_t rank = 0; rank < cost.size(); ++rank) {
            work[id][rank] = static_cast<double>(traffic[id].batches) * cost[rank].batch_us +
                             static_cast<double>(traffic[id].slots) * cost[rank].slot_us;
            full_us[rank] += work[id][rank];
            if (!std::isfinite(full_us[rank])) throw std::overflow_error("expert partition: measured cost overflow");
        }
        const auto rank = baseline.owner(id);
        plan.owner[id] = rank;
        plan.baseline_us[rank] += work[id][rank];
    }

    std::vector<std::uint32_t> order(traffic.size());
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return std::max(work[a][0], work[a][1]) > std::max(work[b][0], work[b][1]);
    });

    auto candidate = plan.owner;
    std::array left{baseline.count(0), baseline.count(1)};
    std::array<double, 2> load{};
    for (auto id : order) {
        auto rank = plan.owner[id];
        const auto peer = 1U - rank;
        if (left[rank] == 0U || (left[peer] != 0U &&
            std::max(load[rank], load[peer] + work[id][peer]) < std::max(load[rank] + work[id][rank], load[peer])))
            rank = peer;
        candidate[id] = rank;
        --left[rank];
        load[rank] += work[id][rank];
    }
    load = {};
    for (std::size_t id = 0; id < candidate.size(); ++id) load[candidate[id]] += work[id][candidate[id]];
    if (std::max(load[0], load[1]) < std::max(plan.baseline_us[0], plan.baseline_us[1])) {
        plan.owner = std::move(candidate);
        plan.planned_us = load;
    } else {
        plan.planned_us = plan.baseline_us;
    }
    return plan;
}

} // namespace strix::pair::experts
