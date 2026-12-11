#pragma once

#include "strix/residency/async_refill.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::cuda::tiered {

class PromotionCopies final : public residency::PromotionDevice {
public:
    explicit PromotionCopies(std::size_t bytes);
    ~PromotionCopies() override;
    PromotionCopies(const PromotionCopies&) = delete;
    PromotionCopies& operator=(const PromotionCopies&) = delete;

    std::span<std::byte> host_buffer(std::size_t index) override;
    void upload(std::size_t index, std::size_t bytes) override;
    residency::CopyState query(std::size_t index) override;
    void drain() noexcept override;
    [[nodiscard]] const std::byte* staged(std::size_t index) const { return pairs_.at(index).device; }

private:
    void release() noexcept;
    struct Pair {
        std::byte* host = nullptr;
        std::byte* device = nullptr;
        cudaEvent_t ready = nullptr;
    };
    std::array<Pair, residency::kPromotionBuffers> pairs_;
    std::size_t bytes_;
    cudaStream_t stream_ = nullptr;
};

void publish_slot(std::int32_t* table, const residency::Move&, cudaStream_t);

}  // namespace strix::cuda::tiered
