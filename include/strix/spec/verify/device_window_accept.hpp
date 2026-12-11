#pragma once

#include "strix/recur/slot_commit.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <array>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_WINDOW_ACCEPT_HD __host__ __device__
#else
#define STRIX_WINDOW_ACCEPT_HD
#endif

namespace strix::spec {

struct DeviceWindowAcceptPlan {
    std::uint64_t next_position = 0;
    std::uint32_t next_input = 0;
    std::uint32_t accepted = 0;
    GdnRowSpanControl commit;
    bool terminal = true;
};

// Select's first member is the draft ID, its second is the target ID. It
// must supply target[keep-1] even when that row has no matching draft input.
template<class Select>
STRIX_WINDOW_ACCEPT_HD constexpr DeviceWindowAcceptPlan plan_device_window_accept(
    std::uint64_t position, std::size_t drafts, std::uint32_t rows, std::uint32_t budget,
    bool prior_terminal, GdnRowSpanControl previous, Select select, DeviceWindowStops stop) {
    const auto limit = rows < budget ? rows : budget;
    const auto keep = prior_terminal ? 0U : static_cast<std::uint32_t>(
        greedy_verified_row_count(drafts, limit, select, stop));
    DeviceWindowAcceptPlan plan;
    plan.next_position = position + keep;
    plan.commit = recur::commit_gdn_slot_prefix(previous, keep);
    if (keep != 0U) {
        plan.accepted = keep - 1U;
        plan.next_input = select(keep - 1U).second;
        plan.terminal = keep == budget || stop(plan.next_input);
    }
    return plan;
}

// The outer scheduler can truncate or discard a prepared prefix. Its
// shorter commit takes precedence and invalidates the device continuation.
constexpr bool can_use_device_window_seed(const DeviceWindowAcceptPlan& plan, std::uint32_t keep) noexcept {
    return keep != 0U && keep == plan.commit.pending_rows && !plan.terminal;
}

// A position in the target session refers to the pending input; the MTP
// cache row for that input is at the preceding position.
struct MtpContinuationPacket {
    DeviceWindowAcceptPlan plan;
    std::uint64_t epoch = 0;
    std::uint64_t predictor_position = 0;
};

// Each lane owns its reply span, recurrent bank and advancing frontier.
// The same operation serves a standalone window and one lane of a cohort.
template<class Select>
STRIX_WINDOW_ACCEPT_HD constexpr MtpContinuationPacket plan_device_window_packet(
    std::uint64_t position, std::uint64_t epoch, std::uint32_t pending,
    std::size_t drafts, std::uint32_t rows, std::uint32_t budget,
    GdnRowSpanControl previous, Select select, DeviceWindowStops stop) {
    const auto plan = plan_device_window_accept(position, drafts, rows, budget,
        stop(pending), previous, select, stop);
    return {plan, epoch, plan.next_position - static_cast<std::uint64_t>(plan.next_position != 0U)};
}

struct MtpContinuationRead {
    const MtpContinuationPacket* packet = nullptr;
    std::uint64_t epoch = 0;
    std::uint32_t token = 0;
    GdnRowSpanControl commit{};
};

STRIX_WINDOW_ACCEPT_HD constexpr bool mtp_continuation_matches(
    MtpContinuationRead next, std::uint64_t predictor_position) noexcept {
    return next.packet && next.epoch != 0U && next.packet->epoch == next.epoch &&
        !next.packet->plan.terminal && next.commit.pending_rows != 0U &&
        next.packet->plan.commit.pending_rows == next.commit.pending_rows &&
        next.packet->plan.commit.pending_slot == next.commit.pending_slot &&
        next.packet->predictor_position == predictor_position &&
        next.packet->plan.next_position != 0U && next.packet->plan.next_position - 1U == predictor_position &&
        next.packet->plan.next_input == next.token;
}

constexpr bool mtp_continuation_agrees(const MtpContinuationPacket& actual,
    const MtpContinuationPacket& expected, bool check_bank) noexcept {
    return actual.epoch == expected.epoch && actual.predictor_position == expected.predictor_position &&
        actual.plan.next_position == expected.plan.next_position && actual.plan.next_input == expected.plan.next_input &&
        actual.plan.accepted == expected.plan.accepted && actual.plan.terminal == expected.plan.terminal &&
        actual.plan.commit.pending_rows == expected.plan.commit.pending_rows &&
        (!check_bank || actual.plan.commit.pending_slot == expected.plan.commit.pending_slot);
}

// Two slots per session, spanning window shapes. A busy slot is still held by
// a device reader or by feedback awaiting collection. Epoch 0 is reserved.
class MtpContinuationEpochs {
public:
    struct Reservation { std::size_t slot; std::uint64_t epoch; };

    [[nodiscard]] constexpr Reservation reserve(const std::array<bool, 2>& busy) noexcept {
        for (std::size_t n = 0; n < busy.size(); ++n) {
            const auto idx = (next_slot_ + n) % busy.size();
            if (!busy[idx]) {
                if (++epoch_ == 0U) ++epoch_;
                next_slot_ = (idx + 1U) % busy.size();
                return {idx, epoch_};
            }
        }
        return {0U, 0U};
    }

    explicit constexpr MtpContinuationEpochs(std::uint64_t epoch = 0) : epoch_(epoch) {}

private:
    std::uint64_t epoch_;
    std::size_t next_slot_ = 0;
};

} // namespace strix::spec

#undef STRIX_WINDOW_ACCEPT_HD
