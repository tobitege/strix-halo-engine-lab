#include "strix/pair/expert_dispatch.hpp"

#include <atomic>
#include <barrier>
#include <bit>
#include <iostream>
#include <thread>

namespace {
namespace ep = strix::pair::experts;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void balance() {
    const auto baseline = ep::Residency::from_bounds({0, 3, 6});
    ep::RouteStats stats(6);
    stats.observe(std::array{0U, 0U, 1U, 2U, 3U, 4U, 5U});
    for (unsigned i = 0; i < 10; ++i) stats.observe(std::array{0U, 0U, 1U});
    check(stats.traffic()[0].batches == 11 && stats.traffic()[0].slots == 22, "batch vs slot traffic");
    try {
        stats.observe(std::array{0U, 6U});
        check(false, "accepted invalid expert id");
    } catch (const std::out_of_range&) {
        check(stats.traffic()[0].slots == 22U, "invalid routing batch changed calibration");
    }

    const std::array cost{ep::ExpertCost{1., 1.}, ep::ExpertCost{1., 1.}};
    const auto plan = ep::balance_partition(baseline, stats.traffic(), cost);
    check(plan.baseline_us == std::array{57., 6.}, "contiguous residency cost");
    check(plan.planned_us == std::array{37., 26.}, "observed skew was not spread");
    check(plan.owner[0] != plan.owner[1] && std::ranges::count(plan.owner, 0U) == 3, "rank budget or hot split");
    check(plan.owner == ep::balance_partition(baseline, stats.traffic(), cost).owner, "unstable load plan");

    const auto empty = ep::balance_partition(baseline, ep::RouteStats(6).traffic(), cost);
    check(empty.owner == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1}, "no data changed residency");
    ep::RouteStats singleton(6);
    singleton.observe(std::array{3U, 3U, 3U, 3U});
    auto asym = cost;
    asym[1] = {5., 3.};
    const auto fast = ep::balance_partition(baseline, singleton.traffic(), asym);
    check(fast.owner[3] == 0U && fast.planned_us[0] == 5., "calibrated rank rate ignored");
    const auto peer_with = [&](const ep::ExpertPartition& peer) {
        return [&](std::span<const std::byte>, std::span<std::byte> in) {
            std::ranges::copy(std::as_bytes(std::span(peer.owner)), in.begin());
        };
    };
    ep::agree_expert_partition(plan, peer_with(plan));
    bool refused = false;
    try { ep::agree_expert_partition(plan, peer_with(empty)); }
    catch (const std::runtime_error&) { refused = true; }
    check(refused, "mismatched startup maps must refuse before loading weights");
}

struct Loopback {
    std::barrier<> gate{2};
    std::array<std::span<const std::byte>, 2> tx;
    std::array<unsigned, 2> hops{};
};

class Endpoint final : public strix::dist::Transport {
public:
    Endpoint(Loopback& link, unsigned rank) : link_(link), rank_(rank) {}
    std::string name() const override { return "expert-loopback"; }
    bool verifies_delivery() const noexcept override { return true; }
    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected receive"); }
    void exchange(std::span<const std::byte>, std::span<std::byte>) override {
        throw std::logic_error("expected overlapped exchange");
    }
    void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in,
                             void (*on_wire)(void*), void* context) override {
        link_.tx[rank_] = out;
        link_.gate.arrive_and_wait();
        ++link_.hops[rank_];
        on_wire(context);
        // Keep delivery pending until both hooks execute.
        link_.gate.arrive_and_wait();
        const auto peer = link_.tx[1U - rank_];
        check(peer.size() == in.size(), "asymmetric frame was not padded");
        std::ranges::copy(peer, in.begin());
        link_.gate.arrive_and_wait();
    }
private:
    Loopback& link_;
    unsigned rank_;
};

void roundtrip(bool replicated) {
    const ep::ExpertPartition partition{{0, 1, 1, 0}};
    const std::array owners{0U, 0U, 1U, 0U};
    const std::array ids{1U, 2U, 0U, 3U, 0U, 3U, 0U, 2U, 0U, 1U, 1U, 2U};
    constexpr std::size_t top_k = 3;
    const auto plan = ep::dispatch_experts(partition, ids, top_k,
                                           replicated ? std::span<const unsigned>{} : std::span<const unsigned>(owners));
    if (!replicated) {
        check(plan[0].dispatch == std::vector<std::size_t>{0, 3}, "remote experts must share one input transfer per row");
        check(plan[1].dispatch == std::vector<std::size_t>{2}, "asymmetric dispatch is preserved");
        check(plan[1].returns.size() == 5 && plan[0].returns.size() == 2, "one unreduced result per crossing slot");
    }
    const std::array values{1.F, 2.F, 3.F, 4.F};
    const auto contribution = [](std::size_t index, unsigned id, float row) {
        constexpr std::array factor{1.e20F, 1.F, -1.e20F};
        return factor[index % top_k] * row + static_cast<float>(id);
    };

    Loopback loop;
    std::array<std::vector<std::byte>, 2> result;
    std::array<std::exception_ptr, 2> errors{};
    std::array<unsigned, 2> dense_masks{};
    std::atomic_uint jobs{0U};
    auto worker = [&](unsigned rank) {
        Endpoint endpoint(loop, rank);
        try {
            result[rank] = ep::run_expert_step(plan, rank, {sizeof(float), sizeof(float)},
                [&](std::size_t where) {
                    check(replicated || owners[where] == rank, "read nonlocal input directly");
                    return std::as_bytes(std::span(&values[where], 1));
                },
                [&](auto slots, auto row, std::span<std::byte> result_bytes) {
                    jobs += static_cast<unsigned>(slots.size());
                    for (std::size_t i = 0; i < slots.size(); ++i) {
                        const auto slot = slots[i];
                        check(partition.owner[slot.expert] == rank, "nonresident expert executed");
                        float x;
                        std::memcpy(&x, row(slot.row).data(), sizeof(x));
                        const auto y = contribution(slot.index, slot.expert, x);
                        std::memcpy(result_bytes.data() + i * sizeof(y), &y, sizeof(y));
                    }
                },
                [&](ep::ExpertFrame phase, auto out, auto in, auto hook) {
                    const auto bit = phase == ep::ExpertFrame::dispatch ? 1U : 2U;
                    check((dense_masks[rank] & bit) == 0U, "overlap hook executed before exchange");
                    ep::exchange_expert_frame(endpoint, out, in, hook);
                    check((dense_masks[rank] & bit) != 0U, "overlap hook missing inside exchange");
                },
                [&](ep::ExpertFrame phase) {
                    dense_masks[rank] |= phase == ep::ExpertFrame::dispatch ? 1U : 2U;
                });
        } catch (...) {
            errors[rank] = std::current_exception();
        }
    };
    std::jthread a(worker, 0U), b(worker, 1U);
    a.join();
    b.join();
    check(jobs == ids.size(), "missing or repeated expert evaluation");
    const auto cost = ep::price_expert_frames(plan, {4U, 4U}, {34., 1. / 3500., 0.});
    check((replicated && cost[0] == 0.) || (!replicated && cost[0] == 34. + 8. / 3500.), "dispatch pricing");
    check(cost[1] == 34. + (replicated ? 24. : 20.) / 3500., "combine pricing");
    for (unsigned rank = 0; rank < 2; ++rank) {
        if (errors[rank]) std::rethrow_exception(errors[rank]);
        check(loop.hops[rank] == (replicated ? 1U : 2U) && dense_masks[rank] == 3U, "wire or overlap phases lost");
        std::size_t offset = 0;
        for (std::size_t row = 0; row < owners.size(); ++row) {
            if (!replicated && owners[row] != rank) continue;
            float expected = 0.25F, combined = 0.25F;
            for (std::size_t k = 0; k < top_k; ++k) {
                const auto index = row * top_k + k;
                float slot;
                check(offset + sizeof(slot) <= result[rank].size(), "missing output slot");
                std::memcpy(&slot, result[rank].data() + offset, sizeof(slot));
                offset += sizeof(slot);
                const auto reference = contribution(index, ids[index], values[row]);
                check(std::bit_cast<std::uint32_t>(slot) == std::bit_cast<std::uint32_t>(reference), "slot bits or order");
                expected += reference;
                combined += slot;
            }
            check(std::bit_cast<std::uint32_t>(expected) == std::bit_cast<std::uint32_t>(combined), "combine order");
        }
        check(offset == result[rank].size(), "unexpected output slots");
    }
}

void empty_route() {
    const auto plan = ep::dispatch_experts(ep::ExpertPartition{{0, 1}}, {}, 2);
    for (unsigned rank = 0; rank < 2; ++rank) {
        unsigned dense = 0;
        const auto joined = ep::run_expert_step(plan, rank, {4U, 4U},
            [](std::size_t) -> std::span<const std::byte> { throw std::logic_error("unexpected row"); },
            [](auto, auto, auto) { throw std::logic_error("unexpected expert computation"); },
            [](ep::ExpertFrame, auto, auto, auto) { throw std::logic_error("unexpected exchange"); },
            [&](ep::ExpertFrame) { ++dense; });
        check(joined.empty() && dense == 2U, "empty routes still run independent work");
    }
}

void placement_prices_wire() {
    const auto base = ep::Residency::from_bounds({0U, 2U, 4U});
    constexpr std::array ids{0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U};
    const std::array<unsigned, ids.size()> owners{};
    const std::array samples{ep::ExpertRouteSample{ids, 1U, owners}};
    const std::array cost{ep::ExpertCost{1., 1.}, ep::ExpertCost{1., 1.}};
    const auto fast = ep::balance_dispatch_partition(base, samples, cost, {4U, 4U}, {0.01, 0.0001, 0.});
    check(fast.owner[0] != fast.owner[1], "small dispatch and combine admit the balanced placement");
    const auto slow = ep::balance_dispatch_partition(base, samples, cost, {4U, 4U}, {10., 0.1, 0.});
    check(slow.owner == std::vector<std::uint32_t>{0, 0, 1, 1}, "wire prices keep the incumbent placement");
}
} // namespace

int main() {
    try {
        balance();
        placement_prices_wire();
        roundtrip(false);
        roundtrip(true);
        empty_route();
    } catch (const std::exception& e) {
        std::cerr << "expert pair: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
