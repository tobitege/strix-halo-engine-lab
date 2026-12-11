#pragma once

#include "strix/dist/communicator_hip.hpp"
#include "strix/hip_token_sampling_device.hpp"
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/pair_sampled_windows.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::serve {

// Retains independent verify passes until the scheduler commits the round.
// Only rank 0 reads joined logits or submits a sampler. The model supplies
// score and hidden row views on the same stream it uses for verify and catch-up.
class HipPairSampleScores {
public:
    ~HipPairSampleScores() {
        if (retained_) (void)hipStreamSynchronize(stream_);
    }

    void bind(dist::Communicator* link, std::uint32_t shard_width, std::size_t hidden_width, bool candidate) {
        link_ = link;
        shard_width_ = shard_width;
        hidden_width_ = hidden_width;
        lead_ = !link_ || link_->group().rank == 0U;
        device_ = candidate;
        if (link_) {
            const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::control), 0U, 0U};
            device_ = link_->agree_exchange(candidate, sizeof(float), sizeof(float), tag);
        }
    }

    [[nodiscard]] bool samples_on_device() const noexcept { return device_; }
    [[nodiscard]] std::uint32_t pitch() const noexcept { return link_ ? 2U * shard_width_ : shard_width_; }
    [[nodiscard]] const float* hidden(std::uint32_t row) const noexcept {
        return hidden_.data() + std::size_t{row} * hidden_width_;
    }

    void begin(std::size_t verify_rows, std::size_t score_rows) {
        host_image_ = {};
        score_rows_ = score_rows;
        const auto shard_values = score_rows_ * shard_width_;
        hidden_.reserve(verify_rows * hidden_width_);
        if (!device_) {
            host_shard_.reserve(shard_values);
            return;
        }
        local_.reserve(shard_values);
        if (!link_) return;
        peer_.reserve(shard_values);
        if (lead_) joined_.reserve(score_rows_ * pitch());
    }

    void retain(hipStream_t stream, const float* hidden_rows, const float* logits,
                std::uint32_t first, std::uint32_t rows, std::span<const ScoreRowCopy> copies) {
        stream_ = stream;
        retained_ = true;
        check(hipMemcpyAsync(hidden_.data() + std::size_t{first} * hidden_width_, hidden_rows,
                             rows * hidden_width_ * sizeof(float), hipMemcpyDeviceToDevice, stream),
              "retain verify hidden rows");
        auto* const destination = device_ ? local_.data() : host_shard_.data();
        const auto kind = device_ ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost;
        const auto width = std::size_t{shard_width_};
        for (const auto& copy : copies) {
            check(hipMemcpyAsync(destination + copy.destination * width, logits + copy.source * width,
                                 copy.rows * width * sizeof(float), kind, stream), "retain verify score rows");
        }
    }

    void finish(hipStream_t stream) {
        if (device_) {
            if (link_) gather_device(stream);
            return;
        }
        check(hipStreamSynchronize(stream), "retain verify scores completion");
        const auto frame = link_ ? link_->max_bytes() / sizeof(float) : 0U;
        host_image_ = host_gather_.gather({host_shard_.data(), score_rows_ * shard_width_},
            shard_width_, link_ != nullptr, lead_, frame, [&](std::span<const float> send, std::span<float> receive) {
                link_->exchange_host(std::as_bytes(send), std::as_writable_bytes(receive), score_tag());
            });
    }

    [[nodiscard]] std::span<const float> row(std::uint32_t offset, std::uint32_t vocabulary, hipStream_t stream) {
        if (!lead_ || offset >= score_rows_ || vocabulary > pitch())
            throw std::logic_error("pair sampled windows: score row is unavailable");
        if (device_ && host_image_.empty()) {
            host_fallback_.resize(score_rows_ * pitch());
            check(hipMemcpyAsync(host_fallback_.data(), device_image(), host_fallback_.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream), "read reference score image");
            check(hipStreamSynchronize(stream), "read reference scores completion");
            check_link();
            host_image_ = host_fallback_;
        }
        return host_image_.subspan(std::size_t{offset} * pitch(), vocabulary);
    }

    void sample(std::span<CohortSampleWindow> windows, std::uint32_t vocabulary, hipStream_t stream) {
        if (!lead_ || !device_ || vocabulary > pitch())
            throw std::logic_error("pair sampled windows: device score image is unavailable");
        sample_device_windows([&]() -> auto& {
            if (!sampler_)
                sampler_ = std::make_unique<HipTokenSamplerDevice>(vocabulary, 16U);
            return *sampler_;
        }, windows, [&](std::uint32_t first, std::size_t count) -> const float* {
            if (first >= score_rows_ || count > score_rows_ - first) return nullptr;
            return device_image() + std::size_t{first} * pitch();
        }, pitch(), vocabulary, true, stream);
        check_link();
    }

private:
    void check_link() {
        if (!link_) return;
        try {
            link_->check_exchanges();
        } catch (const std::exception& error) {
            link_->cancel_pending(error.what());
            throw;
        }
    }

    static void check(hipError_t result, const char* operation) {
        if (result != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(result));
    }

    template<bool Host>
    class Buffer {
        struct Free {
            void operator()(float* pointer) const noexcept {
                if constexpr (Host) (void)hipHostFree(pointer);
                else (void)hipFree(pointer);
            }
        };
        std::unique_ptr<float, Free> data_;
        std::size_t capacity_ = 0;
    public:
        void reserve(std::size_t values) {
            if (values <= capacity_) return;
            void* fresh = nullptr;
            const auto bytes = values * sizeof(float);
            if constexpr (Host) check(hipHostMalloc(&fresh, bytes), "pair score pinned memory");
            else check(hipMalloc(&fresh, bytes), "pair score device memory");
            data_.reset(static_cast<float*>(fresh));
            capacity_ = values;
        }
        [[nodiscard]] float* data() const noexcept { return data_.get(); }
    };

    [[nodiscard]] dist::Tag score_tag() {
        return {static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0U, frame_++};
    }

    [[nodiscard]] const float* device_image() const noexcept {
        return link_ ? joined_.data() : local_.data();
    }

    void gather_device(hipStream_t stream) {
        const auto values = score_rows_ * shard_width_;
        const auto frame = link_->host_routed(values * sizeof(float)) ? link_->max_bytes() / sizeof(float) : values;
        for_each_score_frame(values, frame, [&](std::size_t first, std::size_t count) {
            auto* const local = local_.data() + first;
            auto* const peer = peer_.data() + first;
            const auto tag = score_tag();
            const auto bytes = count * sizeof(float);
            if (!link_->transfer(stream, !lead_, lead_ ? peer : local, bytes, tag))
                link_->exchange(stream, local, peer, bytes, tag);
        });
        if (!lead_) return;
        const auto shard_pitch = shard_width_ * sizeof(float);
        check(hipMemcpy2DAsync(joined_.data(), 2U * shard_pitch, local_.data(), shard_pitch, shard_pitch,
                               score_rows_, hipMemcpyDeviceToDevice, stream), "join rank 0 score rows");
        check(hipMemcpy2DAsync(joined_.data() + shard_width_, 2U * shard_pitch, peer_.data(), shard_pitch, shard_pitch,
                               score_rows_, hipMemcpyDeviceToDevice, stream), "join rank 1 score rows");
    }

    dist::Communicator* link_ = nullptr;
    hipStream_t stream_ = nullptr;
    bool lead_ = true, device_ = false, retained_ = false;
    std::uint32_t shard_width_ = 0;
    std::size_t hidden_width_ = 0, score_rows_ = 0;
    std::uint64_t frame_ = 0;
    Buffer<false> hidden_, local_, peer_, joined_;
    Buffer<true> host_shard_;
    PairScoreRows host_gather_;
    std::span<const float> host_image_;
    std::vector<float> host_fallback_;
    std::unique_ptr<HipTokenSamplerDevice> sampler_;
};

} // namespace strix::serve
