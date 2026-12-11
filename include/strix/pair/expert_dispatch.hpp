#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/pair/expert_partition.hpp"

#include <cstring>

namespace strix::pair::experts {

struct ExpertSlot {
    std::size_t index; // original flat top-k position, independent of residency
    std::size_t row;
    std::uint32_t expert;
};

struct ExpertWork {
    std::vector<std::size_t> dispatch;  // outgoing rows, each once and in row order
    std::vector<ExpertSlot> compute;    // locally resident work in slot order
    std::vector<std::size_t> returns;   // computed slots to send to the peer
    std::vector<std::size_t> combine;   // slots to hand back to the engine in its original order
};

// Both ranks build this from the same immutable ownership map and logical route table.
// For replicated rows only the results cross the link; for sharded rows each token has
// an input owner and the same rank consumes its ordered slot results. A backend with
// independent routers must make their route tables common before entering this step.
[[nodiscard]] inline std::array<ExpertWork, 2> dispatch_experts(
    const ExpertPartition& partition, std::span<const std::uint32_t> ids, std::size_t top_k,
    std::span<const std::uint32_t> row_owners = {}) {
    if (top_k == 0U || ids.size() % top_k != 0U || partition.owner.empty())
        throw std::invalid_argument("expert dispatch: invalid bank or top-k geometry");
    const bool replicated = row_owners.empty();
    if ((!replicated && row_owners.size() != ids.size() / top_k) ||
        std::ranges::any_of(row_owners, [](auto rank) { return rank > 1U; }) ||
        std::ranges::any_of(partition.owner, [](auto rank) { return rank > 1U; }))
        throw std::invalid_argument("expert dispatch: invalid pair ownership");

    std::array<ExpertWork, 2> work;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const auto id = ids[index];
        const auto row = index / top_k;
        const auto rank = partition.owner.at(id);
        const auto peer = 1U - rank;
        work[rank].compute.push_back({index, row, id});
        if (replicated || row_owners[row] == peer) {
            work[rank].returns.push_back(index);
            work[peer].combine.push_back(index);
            auto& send = work[peer].dispatch;
            if (!replicated && (send.empty() || send.back() != row)) send.push_back(row);
        }
        if (replicated || row_owners[row] == rank) work[rank].combine.push_back(index);
    }
    return work;
}

enum class ExpertFrame { dispatch, combine };

struct ExpertWire {
    std::size_t input_bytes;  // bytes of one native expert input row
    std::size_t slot_bytes;   // bytes of one native result slot
};

[[nodiscard]] inline std::size_t expert_frame_bytes(std::size_t rows, std::size_t pitch) {
    if (pitch == 0U || rows > std::vector<std::byte>{}.max_size() / pitch)
        throw std::length_error("expert dispatch: invalid frame size");
    return rows * pitch;
}

// Before overlap and staging. Padding on symmetric transports consumes the smaller
// direction's slack and leaves the critical direction's byte count unchanged.
[[nodiscard]] inline std::array<double, 2> price_expert_frames(const std::array<ExpertWork, 2>& plan,
                                                              ExpertWire wire, const dist::LinkCost& link) {
    if (!link.valid()) throw std::invalid_argument("expert dispatch: invalid link cost");
    const auto dispatch = expert_frame_bytes(std::max(plan[0].dispatch.size(), plan[1].dispatch.size()), wire.input_bytes);
    const auto combine = expert_frame_bytes(std::max(plan[0].returns.size(), plan[1].returns.size()), wire.slot_bytes);
    return {dispatch == 0U ? 0. : link.exchange_us(dispatch), combine == 0U ? 0. : link.exchange_us(combine)};
}

struct ExpertRouteSample {
    std::span<const std::uint32_t> ids;
    std::size_t top_k;
    std::span<const std::uint32_t> row_owners{};
};

// Evaluate the balanced map against the same committed routing samples as
// the incumbent. A faster compute barrier must also pay for any additional
// dispatch and combine bytes before the map is admitted.
[[nodiscard]] inline ExpertPartition balance_dispatch_partition(
    const Residency& baseline, std::span<const ExpertRouteSample> samples,
    const std::array<ExpertCost, 2>& cost, ExpertWire wire, const dist::LinkCost& link) {
    if (!link.valid() || wire.input_bytes == 0U || wire.slot_bytes == 0U)
        throw std::invalid_argument("expert placement: invalid measured link or frame geometry");
    RouteStats stats(baseline.experts());
    for (const auto& sample : samples) stats.observe(sample.ids);
    auto candidate = balance_partition(baseline, stats.traffic(), cost);
    ExpertPartition incumbent = candidate;
    incumbent.planned_us = incumbent.baseline_us;
    for (std::uint32_t id = 0; id < baseline.experts(); ++id) incumbent.owner[id] = baseline.owner(id);
    if (candidate.owner == incumbent.owner) return incumbent;
    double before = std::max(candidate.baseline_us[0], candidate.baseline_us[1]);
    double after = std::max(candidate.planned_us[0], candidate.planned_us[1]);
    for (const auto& sample : samples) {
        const auto price = [&](const ExpertPartition& partition) {
            const auto work = dispatch_experts(partition, sample.ids, sample.top_k, sample.row_owners);
            const auto wire_us = price_expert_frames(work, wire, link);
            return wire_us[0] + wire_us[1];
        };
        before += price(incumbent);
        after += price(candidate);
    }
    return after < before ? std::move(candidate) : std::move(incumbent);
}

// Host binding for symmetric transports. Use a transport that verifies delivery (or a
// checked engine exchange callback below). Drain each transfer even if the dense hook fails.
template<class Dense>
void exchange_expert_frame(dist::Transport& transport, std::span<const std::byte> out, std::span<std::byte> in,
                           Dense&& dense) {
    if (!transport.verifies_delivery()) throw std::invalid_argument("expert dispatch: unchecked transport");
    const auto size = std::max(out.size(), in.size());
    std::vector<std::byte> tx, rx;
    auto send = out;
    auto receive = in;
    if (out.size() < size) {
        tx.resize(size);
        std::ranges::copy(out, tx.begin());
        send = tx;
    }
    if (in.size() < size) {
        rx.resize(size);
        receive = rx;
    }
    std::exception_ptr error;
    auto on_wire = [&] {
        try { dense(); } catch (...) { error = std::current_exception(); }
    };
    using Hook = decltype(on_wire);
    transport.exchange_overlapped(send, receive, [](void* context) {
        (*static_cast<Hook*>(context))();
    }, &on_wire);
    if (error) std::rethrow_exception(error);
    if (!rx.empty()) std::ranges::copy(std::span(rx).first(in.size()), in.begin());
}

// Host byte-staging driver. The caller wraps the rank session in PairAbortOnUnwind and
// keeps layer/step ordering on both ranks. exchange(frame, out, in, on_wire) completes
// checked I/O and calls on_wire exactly once; the dense work may enqueue independent
// GPU work but must not consume the frame in flight or reenter the pair channel.
// evaluate(jobs, input_for_row, result_bytes) writes one native slot per job, in job
// order. The returned bytes contain slots in `combine` order, ready for the engine's
// existing weighted reduction. No floats are decoded, reduced or cast on the wire.
template<class LocalRow, class Evaluate, class Exchange, class Dense>
[[nodiscard]] std::vector<std::byte> run_expert_step(const std::array<ExpertWork, 2>& plan, std::uint32_t rank,
                                                    ExpertWire wire, LocalRow&& local_row, Evaluate&& evaluate,
                                                    Exchange&& exchange, Dense&& dense) {
    const auto& local = plan.at(rank);
    const auto& peer = plan[1U - rank];
    const auto transfer = [&](ExpertFrame phase, std::span<const std::byte> out, std::span<std::byte> in) {
        const auto overlap = [&] { dense(phase); };
        if (out.empty() && in.empty()) overlap();
        else exchange(phase, out, in, overlap);
    };
    const auto input_row = [&](std::size_t row) -> std::span<const std::byte> {
        std::span<const std::byte> bytes = local_row(row);
        if (bytes.size() != wire.input_bytes) throw std::invalid_argument("expert dispatch: bad local row size");
        return bytes;
    };
    std::vector<std::byte> computed(expert_frame_bytes(local.compute.size(), wire.slot_bytes));
    {
        std::vector<std::byte> input_out(expert_frame_bytes(local.dispatch.size(), wire.input_bytes));
        std::vector<std::byte> input_in(expert_frame_bytes(peer.dispatch.size(), wire.input_bytes));
        for (std::size_t i = 0; i < local.dispatch.size(); ++i)
            std::memcpy(input_out.data() + i * wire.input_bytes, input_row(local.dispatch[i]).data(), wire.input_bytes);
        transfer(ExpertFrame::dispatch, input_out, input_in);
        if (!local.compute.empty()) {
            const auto row = [&](std::size_t id) -> std::span<const std::byte> {
                const auto it = std::ranges::lower_bound(peer.dispatch, id);
                if (it == peer.dispatch.end() || *it != id) return input_row(id);
                const auto offset = static_cast<std::size_t>(it - peer.dispatch.begin()) * wire.input_bytes;
                return std::span(input_in).subspan(offset, wire.input_bytes);
            };
            evaluate(std::span(local.compute), row, std::span(computed));
        }
    }

    std::vector<std::byte> slot_out(expert_frame_bytes(local.returns.size(), wire.slot_bytes));
    std::vector<std::byte> slot_in(expert_frame_bytes(peer.returns.size(), wire.slot_bytes));
    std::size_t from = 0;
    for (std::size_t i = 0; i < local.returns.size(); ++i) {
        while (local.compute.at(from).index != local.returns[i]) ++from;
        std::memcpy(slot_out.data() + i * wire.slot_bytes, computed.data() + from * wire.slot_bytes, wire.slot_bytes);
    }
    transfer(ExpertFrame::combine, slot_out, slot_in);
    std::vector<std::byte> joined(expert_frame_bytes(local.combine.size(), wire.slot_bytes));
    std::size_t own = 0, remote = 0;
    for (std::size_t i = 0; i < local.combine.size(); ++i) {
        const auto index = local.combine[i];
        while (own < local.compute.size() && local.compute[own].index < index) ++own;
        const std::byte* bytes;
        if (own < local.compute.size() && local.compute[own].index == index) {
            bytes = computed.data() + own * wire.slot_bytes;
        } else {
            if (peer.returns.at(remote) != index) throw std::logic_error("expert combine: peer slot out of order");
            bytes = slot_in.data() + remote++ * wire.slot_bytes;
        }
        std::memcpy(joined.data() + i * wire.slot_bytes, bytes, wire.slot_bytes);
    }
    return joined;
}

} // namespace strix::pair::experts
