#pragma once

#include "serve/speculative_round.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace strix::spec::test {

struct FixtureUsableRows {
    unsigned* dest;
    __device__ void operator()(std::size_t lane) const {
        dest[lane] = 3U - static_cast<unsigned>(lane);
    }
};

// A full match up to stop, a mismatch on the first draft, and an unusable
// proposal. The reply must preserve the separate pick, keep and usable ranges.
inline void chained_round_reply() {
    namespace gpu = device::native;
    constexpr unsigned rows = 8U, vocabulary = 16U, lanes = 3U;
    constexpr std::array<unsigned, rows> ids{1U, 7U, 9U, 2U, 12U, 13U, 3U, 14U};
    constexpr std::array<unsigned, rows> winners{7U, 9U, 10U, 8U, 13U, 2U, 14U, 6U};
    constexpr std::array<session::SlotRows, lanes> groups{{{1U, 3U}, {2U, 3U}, {3U, 2U}}};
    constexpr std::array<unsigned, 1> stop{9U};
    const std::array<std::span<const unsigned>, lanes> stops{stop, std::span<const unsigned>{}, std::span<const unsigned>{}};
    std::array<exec::CohortTableRow, rows> table{};
    std::array<float, rows * vocabulary> scores{};
    for (unsigned row = 0U; row < rows; ++row) {
        table[row].token = ids[row];
        scores[row * vocabulary + winners[row]] = 1.0F;
    }

    gpu::StreamOwner stream;
    gpu::Buffer<float> logits(scores.size());
    gpu::Buffer<unsigned> flags(rows);
    gpu::copy(logits.data(), scores.data(), sizeof(scores), gpu::host_to_device, stream.get());
    core::ResidentGreedy greedy(rows, vocabulary);
    greedy.reserve_device_only();
    core::CohortGreedyPrefix prefix;
    if (!prefix.prepare(groups, ids, stops)) throw std::runtime_error("could not prepare fixture prefixes");
    serve::SpeculativeRoundGraph graph(stream.get(), rows, true);
    if (!graph.native_reply()) throw std::runtime_error("could not allocate the chained fixture reply");
    const exec::CohortProgramKey key{.width = rows};

    double replay_us = 0.0;
    constexpr unsigned repetitions = 16U;
    for (unsigned repeat = 0U; repeat <= repetitions; ++repeat) {
        const auto status = unsigned{repeat == repetitions};
        std::array<unsigned, rows> host_flags{};
        host_flags.back() = status;
        gpu::copy(flags.data(), host_flags.data(), sizeof(host_flags), gpu::host_to_device, stream.get());
        const auto start = std::chrono::steady_clock::now();
        const auto submitted = graph.submit(table, key, true, rows, [&](const auto* resident, bool capturing) {
            greedy.enqueue_rows(logits.span(), rows, vocabulary, stream.get(), false);
            gpu::check(core::pointwise::elements(lanes, FixtureUsableRows{prefix.device_usable()}, stream.get()),
                       "stage fixture usable rows");
            prefix.enqueue(lanes, greedy, stream.get(), resident);
            graph.enqueue_reply(flags.span(), capturing, greedy.device_picks(), rows, &prefix, lanes);
            graph.signal_reply(capturing);
        }, serve::SpeculativeRoundGraph::ChainedReply{lanes, {}});
        if (!submitted.chained || submitted.captured != (repeat == 0U) || graph.wait_reply() != status)
            throw std::runtime_error("chained fixture graph or status mismatch");
        if (repeat != 0U)
            replay_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();

        std::array<unsigned, rows> top{};
        for (unsigned row = 0U; row < rows; ++row) top[row] = graph.pick(row);
        std::array<unsigned, lanes> keep{}, usable{};
        auto accepted = ids;
        accepted[1U] = 0U;
        graph.read_chained_prefixes(groups, top, accepted, keep, usable);
        if (top != winners || keep != std::array{2U, 1U, 1U} || usable != std::array{3U, 2U, 1U} || accepted != ids)
            throw std::runtime_error("chained fixture pick or prefix mismatch");
    }
    std::printf("PASS chained reply lanes=%u rows=%u replays=%u round_trip_us=%.3f\n",
                lanes, rows, repetitions, replay_us / repetitions);
}

}  // namespace strix::spec::test
