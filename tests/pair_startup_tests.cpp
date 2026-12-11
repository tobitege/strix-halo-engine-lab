// Pair startup boundary (include/strix/pair/wire_mode.hpp pair_rank_startup): every pair rank, handoff or prefill-only,
// resolves its route and validation, opens the link and exchanges one admission record before any rank-local refusal or
// solo exit. Both rank entry points run on two threads over an in-memory link with a short connect/receive deadline:
// a refusal on one rank fails both ranks at once with the reason, a missing or closed peer is an error and not a hang,
// and agreed solo / pipelined / prefill-only routes still succeed.
#include "strix/pair/wire_mode.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

using Clock = std::chrono::steady_clock;
constexpr auto kDeadline = std::chrono::milliseconds(300);  // the transport's connect / receive deadline, shortened

// An in-memory pair link: open() waits for the peer's open up to the deadline (the TCP listener's accept deadline), the
// control exchange posts one message and waits for the peer's, and destroying a link is the peer-visible close.
struct Hub {
    std::mutex mutex;
    std::condition_variable changed;
    std::array<bool, 2> opened{}, closed{};
    std::array<std::optional<std::vector<std::byte>>, 2> inbox;  // message addressed to rank i
};

class MemoryLink {
public:
    MemoryLink(Hub& hub, unsigned rank) : hub_(hub), rank_(rank) {}
    MemoryLink(const MemoryLink&) = delete;
    MemoryLink& operator=(const MemoryLink&) = delete;
    ~MemoryLink() {
        const std::lock_guard<std::mutex> lock(hub_.mutex);
        hub_.closed[rank_] = true;
        hub_.changed.notify_all();
    }
    void exchange_control(std::span<const std::byte> out, std::span<std::byte> in) {
        const unsigned peer = 1U - rank_;
        std::unique_lock<std::mutex> lock(hub_.mutex);
        hub_.inbox[peer] = std::vector<std::byte>(out.begin(), out.end());
        hub_.changed.notify_all();
        hub_.changed.wait_for(lock, kDeadline, [&] { return hub_.inbox[rank_].has_value() || hub_.closed[peer]; });
        if (!hub_.inbox[rank_]) {
            if (hub_.closed[peer]) throw std::runtime_error("peer closed the connection");
            throw std::runtime_error("control read: no progress within the deadline");
        }
        const auto bytes = std::move(*hub_.inbox[rank_]);
        hub_.inbox[rank_].reset();
        if (bytes.size() != in.size()) throw std::runtime_error("control size");
        std::memcpy(in.data(), bytes.data(), in.size());
    }

private:
    Hub& hub_;
    unsigned rank_;
};

std::unique_ptr<MemoryLink> open_link(Hub& hub, unsigned rank) {
    std::unique_lock<std::mutex> lock(hub.mutex);
    hub.opened[rank] = true;
    hub.changed.notify_all();
    if (!hub.changed.wait_for(lock, kDeadline, [&] { return hub.opened[1U - rank]; }))
        throw std::runtime_error("no peer connected before the timeout");
    return std::make_unique<MemoryLink>(hub, rank);
}

// One rank's entry: its execution (handoff or prefill-only), the prompt, and its route resolution (which may throw).
struct RankRun {
    bool handoff = false;
    std::uint64_t prompt = 0;
    std::function<strix::pair::PairRouteFacts()> resolve;
};
struct RankOutcome {
    bool ok = false;
    bool solo = false;
    std::string error;
    double ms = 0.0;
};

RankOutcome run_rank(Hub& hub, unsigned rank, const RankRun& run) {
    RankOutcome outcome;
    const auto start = Clock::now();
    try {
        auto started = strix::pair::pair_rank_startup(run.handoff, run.prompt, run.resolve, [&] { return open_link(hub, rank); });
        outcome.ok = static_cast<bool>(started.link);
        outcome.solo = started.admission.solo();
    } catch (const std::exception& e) {
        outcome.error = e.what();
    }
    outcome.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return outcome;
}

std::array<RankOutcome, 2> run_pair(const RankRun& rank0, const RankRun& rank1) {
    Hub hub;
    std::array<RankOutcome, 2> out;
    std::thread peer([&] { out[1] = run_rank(hub, 1U, rank1); });
    out[0] = run_rank(hub, 0U, rank0);
    peer.join();
    return out;
}

std::function<strix::pair::PairRouteFacts()> route(std::uint64_t prefix, std::uint64_t tile) {
    return [=] { return strix::pair::PairRouteFacts{prefix, tile}; };
}

// "Promptly": well before the connect/receive deadline, so no rank waited for a peer that had already decided.
bool prompt_fail(const RankOutcome& o) { return !o.ok && o.ms < static_cast<double>(kDeadline.count()) * 0.8; }
} // namespace

int main() {
    using strix::pair::PairStatus;
    using strix::pair::pipelined_rows_status;
    constexpr std::uint64_t T = 4096U;

    // The shared pair prefill grain.
    expect(pipelined_rows_status(2U * T, T) == PairStatus::ok, "full tiles pass");
    expect(pipelined_rows_status(T + 24U, T) == PairStatus::ok, "a 24-row multiple-of-8 tail passes");
    expect(pipelined_rows_status(T + 4U, T) == PairStatus::unaligned_suffix, "a non-multiple-of-8 prompt is an unaligned suffix");
    expect(pipelined_rows_status(T + 8U, T) == PairStatus::unaligned_suffix, "an 8-row tail is an unaligned suffix");
    expect(pipelined_rows_status(T, 0U) == PairStatus::tiling, "no tiled owner is a tiling refusal");
    expect(pipelined_rows_status(0U, T) == PairStatus::tiling, "no pipelined rows is a tiling refusal");

    // The reviewed case: a one-sided handoff switch with an unaligned suffix. Rank 0 (handoff) chose solo; rank 1
    // (prefill-only) refuses the prompt. Both reach the boundary, both fail at once with the refusal reason.
    {
        const auto r = run_pair({true, T + 4U, route(0U, T)}, {false, T + 4U, route(0U, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]), "refusal vs solo: both ranks fail promptly (" + std::to_string(r[0].ms) +
            " / " + std::to_string(r[1].ms) + " ms)");
        expect(has(r[1].error, "refused on this rank") && has(r[1].error, "unaligned prompt suffix") &&
            has(r[1].error, "16+ row"), "the refusing prefill-only rank names its reason: " + r[1].error);
        expect(has(r[0].error, "refused by the peer rank") && has(r[0].error, "unaligned prompt suffix"),
            "the handoff rank names the peer's refusal: " + r[0].error);
    }
    // Same with the ranks swapped (the listener refuses, the connector chose a pipelined prefix).
    {
        const auto r = run_pair({false, T + 4U, route(0U, T)}, {true, T + 4U, route(T, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]) && has(r[0].error, "refused on this rank") &&
            has(r[1].error, "refused by the peer rank"), "refusal on rank 0 vs pipelined rank 1 fails both promptly");
    }
    // Handoff on one rank only, both routes valid: the post-prefill protocol differs, both fail.
    {
        const auto r = run_pair({true, 2U * T, route(2U * T, T)}, {false, 2U * T, route(0U, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]) && has(r[0].error, "post-prefill protocol") &&
            has(r[1].error, "post-prefill protocol"), "a one-sided handoff fails on both ranks: " + r[0].error);
    }
    // A route resolution that throws on one rank is reported through the exchange, with its message kept locally.
    {
        const auto bad = [] () -> strix::pair::PairRouteFacts { throw std::invalid_argument("bad pair cost table"); };
        const auto r = run_pair({true, 2U * T, bad}, {true, 2U * T, route(2U * T, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]), "a route failure fails both ranks promptly");
        expect(has(r[0].error, "route validation failure") && has(r[0].error, "bad pair cost table"),
            "the failing rank keeps its message: " + r[0].error);
        expect(has(r[1].error, "refused by the peer rank: route validation failure"), "the peer names it: " + r[1].error);
    }
    // Tiling refusal (no tiled owner) on a prefill-only rank.
    {
        const auto r = run_pair({false, 2U * T, route(0U, 0U)}, {false, 2U * T, route(0U, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]) && has(r[0].error, "tiling refusal") && has(r[1].error, "tiling refusal"),
            "a tiling refusal fails both ranks with its name");
    }
    // Missing peer: the peer never starts. An error at the connect deadline, not a hang.
    {
        Hub hub;
        const auto o = run_rank(hub, 0U, {true, 2U * T, route(2U * T, T)});
        expect(!o.ok && has(o.error, "no peer connected") && o.ms < 2000.0,
            "a missing peer is an error at the deadline (" + std::to_string(o.ms) + " ms): " + o.error);
    }
    // Peer opened the link, then closed it before the exchange: the close is seen at once.
    {
        Hub hub;
        std::thread peer([&] { auto link = open_link(hub, 1U); });
        const auto o = run_rank(hub, 0U, {false, 2U * T, route(0U, T)});
        peer.join();
        expect(!o.ok && has(o.error, "peer closed") && o.ms < 2000.0, "a closed peer is an error, not a hang: " + o.error);
    }
    // Agreed routes still succeed.
    {
        auto r = run_pair({true, T + 4U, route(0U, T)}, {true, T + 4U, route(0U, T)});
        expect(r[0].ok && r[1].ok && r[0].solo && r[1].solo, "agreed solo succeeds on both ranks (rank 1 may leave)");
        r = run_pair({true, T + 104U, route(T, T)}, {true, T + 104U, route(T, T)});
        expect(r[0].ok && r[1].ok && !r[0].solo && !r[1].solo, "agreed pipelined handoff succeeds on both ranks");
        r = run_pair({false, T + 24U, route(0U, T)}, {false, T + 24U, route(0U, T)});
        expect(r[0].ok && r[1].ok && !r[0].solo, "agreed prefill-only pipeline succeeds on both ranks");
    }
    // Disagreeing prefixes (both valid) still fail on both ranks.
    {
        const auto r = run_pair({true, 3U * T, route(2U * T, T)}, {true, 3U * T, route(T, T)});
        expect(prompt_fail(r[0]) && prompt_fail(r[1]) && has(r[0].error, "pipelined prefix rows"), "different prefixes fail both");
    }
    if (failures) return 1;
    std::printf("pair startup tests: PASS\n");
    return 0;
}
