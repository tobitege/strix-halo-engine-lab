#pragma once

#include "strix/residency/expert_residency.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace strix::residency {

inline constexpr std::size_t kPromotionBuffers = 2;

struct StagedPromotion {
    Move move;
    std::size_t offset;
    std::size_t bytes;
};

enum class CopyState { copying, ready, failed };

// The adapter owns two equal, bounded host/device staging pairs. An upload
// writes only to unpublished device staging. A failed or ready event means
// the device no longer reads the host buffer. drain() provides that guarantee
// at shutdown, including after a partially submitted upload.
class PromotionDevice {
public:
    virtual ~PromotionDevice() = default;
    virtual std::span<std::byte> host_buffer(std::size_t index) = 0;
    virtual void upload(std::size_t index, std::size_t bytes) = 0;
    virtual CopyState query(std::size_t index) = 0;
    virtual void drain() noexcept = 0;
};

struct AsyncRefillStats {
    std::uint64_t submitted_bytes = 0, published_bytes = 0;
    std::uint64_t failed_batches = 0, cancelled_batches = 0;
};

// Single scheduler thread. The publisher runs only at a consumer barrier and
// must finish installation from device staging before returning. Until then,
// both the old table and the bytes of its referenced slots remain readable.
class AsyncRefill {
public:
    using Source = std::function<bool(const Move&, std::span<std::byte>)>;
    using Publish = std::function<void(std::size_t, std::span<const StagedPromotion>)>;

    explicit AsyncRefill(PromotionDevice& device) : device_(device) {}
    ~AsyncRefill();
    AsyncRefill(const AsyncRefill&) = delete;
    AsyncRefill& operator=(const AsyncRefill&) = delete;

    void submit(std::span<const Move>, std::span<const std::uint64_t> layer_bytes, const Source&);
    void poll(bool consumers_retired, const Publish&);
    void cancel() noexcept;
    [[nodiscard]] const AsyncRefillStats& stats() const noexcept { return stats_; }

private:
    struct Batch {
        std::vector<StagedPromotion> moves;
        std::size_t bytes = 0;
        bool cancelled = false;
    };

    [[nodiscard]] bool reserved(const Move&) const;
    PromotionDevice& device_;
    std::array<Batch, kPromotionBuffers> batches_;
    AsyncRefillStats stats_;
};

}  // namespace strix::residency
