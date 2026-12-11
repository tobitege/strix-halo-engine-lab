#include "strix/spec/device_accept.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/spec/verify/device_window_accept.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

int failures = 0;

void check(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
           std::span<const std::uint32_t> stops, const char* label) {
    const auto host = static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(drafts, target, stops));
    const auto device = strix::spec::device_accept_count(drafts, target, stops);
    bool ok = host == device;
    if (ok && target.size() == drafts.size() + 1U) {
        const auto slot = strix::spec::device_accept_round(drafts.data(), static_cast<std::uint32_t>(drafts.size()),
                                                           target.data(), stops.data(),
                                                           static_cast<std::uint32_t>(stops.size()), 7U);
        ok = slot.accepted == host && slot.bonus == target[host] && slot.next_input == target[host] && slot.round == 7U;
    }
    if (!ok) {
        std::fprintf(stderr, "device accept mismatch (%s): host %u device %u\n", label, host, device);
        ++failures;
    }
}

void check_cohort_packets() {
    using namespace strix::spec;
    constexpr std::array<std::uint32_t, 3> drafts{4U, 5U, 6U};
    constexpr std::array<std::uint32_t, 1> stops{9U};
    struct Lane {
        std::uint64_t position;
        std::array<std::uint32_t, 4> picks;
        std::uint32_t rows, budget, bank, keep, next;
        bool terminal;
    };
    // The lanes share a dispatch, but their widths, stops and recurrent banks differ.
    constexpr std::array<Lane, 4> lanes{{
        {100U, {3U, 5U, 6U, 7U}, 4U, 6U, 0U, 1U, 3U, false},
        {200U, {4U, 5U, 6U, 7U}, 4U, 6U, 1U, 4U, 7U, false},
        {300U, {4U, 9U, 6U, 7U}, 3U, 6U, 0U, 2U, 9U, true},
        {400U, {4U, 5U, 6U, 7U}, 4U, 2U, 1U, 2U, 5U, true},
    }};
    const auto fail=[](const char* reason) {
        std::fprintf(stderr, "cohort device acceptance: %s\n", reason);
        ++failures;
    };
    std::array<MtpContinuationPacket, lanes.size()> first{};
    for (std::size_t round = 0; round < 2; ++round) {
        for (std::size_t lane_index = 0; lane_index < lanes.size(); ++lane_index) {
            const auto& lane = lanes[lane_index];
            const auto position = lane.position + (round == 0 ? 0U : first[lane_index].plan.commit.pending_rows);
            const auto bank = round == 0 ? lane.bank : first[lane_index].plan.commit.pending_slot;
            const auto issued = plan_device_window_packet(position, round + 1U, 1U, lane.rows - 1U,
                lane.rows, lane.budget, strix::GdnRowSpanControl{0U, bank},
                [&](std::size_t row) {
                    if (row >= lane.rows) {
                        fail("read past lane width");
                        return std::pair{0U, 0U};
                    }
                    return std::pair{row + 1U < lane.rows ? drafts[row] : 0U, lane.picks[row]};
                }, DeviceWindowStops{stops.data(), stops.size()});
            const auto& plan = issued.plan;
            if (plan.commit.pending_rows != lane.keep || plan.commit.pending_slot != (bank ^ 1U) ||
                plan.next_position != position + lane.keep || plan.next_input != lane.next ||
                plan.accepted + 1U != lane.keep || plan.terminal != lane.terminal ||
                issued.epoch != round + 1U || issued.predictor_position != plan.next_position - 1U)
                fail("wrong owner frontier");
            if (can_use_device_window_seed(plan, 0U) || can_use_device_window_seed(plan, lane.keep - 1U) ||
                can_use_device_window_seed(plan, lane.keep) == lane.terminal)
                fail("scheduler override retained a stale seed");
            if (round == 0) first[lane_index] = issued;
            else if (mtp_continuation_agrees(issued, first[lane_index], true))
                fail("accepted stale result at advanced frontier");
        }
    }
}

}  // namespace

int main() {
    check_cohort_packets();
    const std::vector<std::uint32_t> none;
    const std::vector<std::uint32_t> eos{2U};
    // Edge cases: no drafts, zero accepted, all accepted, EOS inside / at the end of the match.
    check(none, std::vector<std::uint32_t>{5U}, none, "empty window");
    check(std::vector<std::uint32_t>{9U, 4U}, std::vector<std::uint32_t>{8U, 4U, 1U}, none, "zero accepted");
    check(std::vector<std::uint32_t>{8U, 4U, 6U}, std::vector<std::uint32_t>{8U, 4U, 6U, 3U}, none, "all accepted");
    check(std::vector<std::uint32_t>{8U, 2U, 6U}, std::vector<std::uint32_t>{8U, 2U, 6U, 3U}, eos, "eos matched");
    check(std::vector<std::uint32_t>{2U, 4U}, std::vector<std::uint32_t>{2U, 4U, 3U}, eos, "eos first row");
    check(std::vector<std::uint32_t>{8U, 4U}, std::vector<std::uint32_t>{8U, 4U, 2U}, eos, "eos bonus");
    check(std::vector<std::uint32_t>{8U, 5U}, std::vector<std::uint32_t>{8U, 2U, 1U}, eos, "eos on mismatch");
    check(std::vector<std::uint32_t>{8U, 4U, 6U}, std::vector<std::uint32_t>{8U, 4U}, none, "short target");

    std::mt19937 engine(1234U);
    const auto rng = [&engine] { return static_cast<std::uint32_t>(engine()); };
    for (int iter = 0; iter < 200000; ++iter) {
        const auto count = static_cast<std::size_t>(rng() % 40U);
        const auto vocab = 2U + rng() % 6U;
        std::vector<std::uint32_t> target(count + 1U);
        for (auto& token : target) token = rng() % vocab;
        std::vector<std::uint32_t> drafts(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(count));
        for (auto& token : drafts)
            if (rng() % 8U == 0U) token = rng() % vocab;
        std::vector<std::uint32_t> stops;
        for (std::uint32_t s = rng() % 3U; s > 0U; --s) stops.push_back(rng() % (vocab + 2U));
        check(drafts, target, stops, "random");
    }
    if (failures != 0) return 1;
    std::puts("spec device accept: host prefix and device body agree");
    return 0;
}
