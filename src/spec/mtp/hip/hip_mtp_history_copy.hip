#include "strix/spec/mtp/hip_mtp_history_copy.hpp"

#include <chrono>

namespace strix {

// The HIP greedy runtime's binding of the shared history-copy drafter. The probe is the shared host evaluation
// (lookup::propose_history_copy): the ring is host memory and the runtime branches on the proposal on the host, so the
// former one-block device pass over host-mapped memory added only a launch and a stream wait per cycle.
struct HipMtpHistoryCopy::Impl {
    lookup::HistoryCopyRing history;
    lookup::HistoryCopyLedger ledger;
};

HipMtpHistoryCopy::HipMtpHistoryCopy(std::span<const std::uint32_t> prompt) : impl_(std::make_unique<Impl>()) {
    impl_->history.append(prompt);
}

HipMtpHistoryCopy::~HipMtpHistoryCopy() = default;

lookup::HistoryCopyProposal HipMtpHistoryCopy::propose(std::uint32_t pending, std::uint32_t room,
    std::span<const std::uint32_t> stops, bool priority) {
    auto& p = *impl_;
    if (!p.ledger.may_probe({p.history, pending}, room, priority)) return {};
    const auto start = std::chrono::steady_clock::now();
    auto proposal = lookup::propose_history_copy(p.history, pending, room);
    proposal.stop_at(stops);
    p.ledger.proposed(proposal.count,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return proposal;
}

void HipMtpHistoryCopy::finish(std::uint32_t pending, std::span<const std::uint32_t> emitted,
    std::uint32_t verified, std::uint32_t accepted) noexcept {
    auto& p = *impl_;
    p.ledger.finish(p.history, pending, emitted, verified, accepted);
}

void HipMtpHistoryCopy::cancel() noexcept { impl_->ledger.cancel(); }

const lookup::HistoryCopyStats& HipMtpHistoryCopy::stats() const noexcept { return impl_->ledger.stats(); }

} // namespace strix
