#pragma once

#include "strix/spec/verify/device_window_accept.hpp"
#include "strix/lever.hpp"
#include "strix/spec/mtp/mtp_deferred_default.hpp"
#include <memory>
#include <span>

namespace strix {

struct HipGreedyRowsReply;
class HipMtpDeviceAccept;

struct HipMtpDeviceSeed {
    std::shared_ptr<const std::uint32_t> input;
    std::uint64_t position = 0;
    std::uint32_t token = 0;
    std::shared_ptr<const spec::MtpContinuationPacket> packet;
    std::shared_ptr<HipMtpDeviceAccept> feedback;
    std::shared_ptr<void> target_event;
    spec::MtpContinuationPacket expected{};
    bool check_bank = false;

    void collect_feedback() const;
    [[nodiscard]] spec::MtpContinuationRead continuation() const noexcept {
        return {packet.get(), expected.epoch, token, expected.plan.commit};
    }
};

inline constexpr lever::Decl hip_mtp_continuation_lever{
    "mtp-continuation", "STRIX_MTP_CONTINUATION", lever::Exactness::bitwise, true, {}, {},
    "HIP greedy prefix windows with deferred acceptance feedback, device identity and timing pending"};

[[nodiscard]] bool hip_mtp_device_accept_enabled();
[[nodiscard]] bool hip_mtp_cohort_accept_enabled();
[[nodiscard]] inline bool hip_mtp_continuation_enabled() {
    // Default ON, OFF under YaRN (the row's default_on is the non-YaRN default); explicit 0/1 wins.
    static const auto choice = [] {
        auto row = hip_mtp_continuation_lever;
        row.default_on = spec::mtp_deferred_default_on(spec::MtpRotaryInput::yarn());
        return lever::select(row, lever::Inputs{});
    }();
    return choice.on;
}

class HipMtpDeviceAccept final : public std::enable_shared_from_this<HipMtpDeviceAccept> {
public:
    HipMtpDeviceAccept();
    ~HipMtpDeviceAccept();
    HipMtpDeviceAccept(const HipMtpDeviceAccept&) = delete;
    HipMtpDeviceAccept& operator=(const HipMtpDeviceAccept&) = delete;

    [[nodiscard]] static bool fits(std::size_t drafts, std::size_t stops) noexcept;
    // Called after the head's greedy reduction has been enqueued. The owner
    // keeps the mapped replies and deferred GDN control alive through collect.
    void enqueue(const HipGreedyRowsReply*, const GdnRowSpanControl*, void* stream,
        std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
        std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops, std::uint64_t epoch = 0);
    // Resident proposals use the target completion fence unless a continuation epoch is active.
    void enqueue_resident(const HipGreedyRowsReply*,const GdnRowSpanControl*,void* stream,
        std::uint64_t position,std::uint32_t pending,const std::uint32_t* drafts,std::uint32_t draft_count,
        std::uint32_t rows,std::uint32_t budget,std::span<const std::uint32_t> stops, std::uint64_t epoch = 0);
    [[nodiscard]] const spec::DeviceWindowAcceptPlan& collect();
    [[nodiscard]] HipMtpDeviceSeed seed(std::uint32_t keep);
    [[nodiscard]] bool ready_for_reuse();
    void wait_for_packet(void* stream, void* target_event = nullptr) const;
    [[nodiscard]] HipMtpDeviceSeed continuation(spec::MtpContinuationPacket expected,
        std::uint32_t keep, bool check_bank);
    [[nodiscard]] const spec::MtpContinuationPacket& collect_packet();

private:
    void enqueue_impl(const HipGreedyRowsReply*,const GdnRowSpanControl*,void*,std::uint64_t,
        std::uint32_t,std::span<const std::uint32_t>,const std::uint32_t*,std::uint32_t,
        std::uint32_t,std::uint32_t,std::span<const std::uint32_t>,std::uint64_t epoch);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One post-head acceptance slice on the cohort's verification stream.
// A caller collects only after the existing target completion fence.
class HipMtpCohortAccept final : public std::enable_shared_from_this<HipMtpCohortAccept> {
public:
    [[nodiscard]] static bool fits(std::size_t lanes) noexcept;
    HipMtpCohortAccept();
    ~HipMtpCohortAccept();
    HipMtpCohortAccept(const HipMtpCohortAccept&) = delete;
    HipMtpCohortAccept& operator=(const HipMtpCohortAccept&) = delete;

    void begin(std::size_t lanes, void* stream);
    void enqueue_lane(std::size_t lane, const HipGreedyRowsReply*, const GdnRowSpanControl*, void* stream,
        std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
        std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops);
    [[nodiscard]] std::span<const spec::DeviceWindowAcceptPlan> completed() const;
    [[nodiscard]] HipMtpDeviceSeed seed(std::size_t lane, std::uint32_t keep);
    void release() noexcept;
    void cancel() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strix
