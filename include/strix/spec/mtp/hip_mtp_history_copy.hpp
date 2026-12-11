#pragma once

#include "strix/spec/lookup/history_copy.hpp"

#include <memory>

namespace strix {

class HipMtpHistoryCopy final {
public:
    explicit HipMtpHistoryCopy(std::span<const std::uint32_t> prompt);
    ~HipMtpHistoryCopy();

    [[nodiscard]] lookup::HistoryCopyProposal propose(std::uint32_t pending, std::uint32_t room,
        std::span<const std::uint32_t> stops, bool priority);
    void finish(std::uint32_t pending, std::span<const std::uint32_t> emitted,
        std::uint32_t verified, std::uint32_t accepted) noexcept;
    void cancel() noexcept;
    [[nodiscard]] const lookup::HistoryCopyStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strix
