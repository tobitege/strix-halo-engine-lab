#pragma once

#include "strix/device/runtime.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>

#if defined(__HIPCC__)
#define STRIX_UPLOAD_RT(name) hip##name
#else
#define STRIX_UPLOAD_RT(name) cuda##name
#endif

namespace strix::serve {
namespace resident_upload_detail {

// Kernel arguments own a snapshot at submission. This is the fallback when
// the serial owner enqueues another upload before the pinned source retires.
template <class T>
struct Block {
    static constexpr unsigned capacity = 3072U / sizeof(T);
    T values[capacity];
};

template <class T>
__global__ void upload(T* destination, Block<T> block, unsigned count) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        destination[i] = block.values[i];
}

}  // namespace resident_upload_detail

template <class T>
class ResidentUpload {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 3072U);
public:
    ResidentUpload(std::size_t capacity, device::native::Stream stream)
        : capacity_(capacity), stream_(stream) {
        if (capacity == 0U || capacity > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::invalid_argument("invalid resident upload capacity");
        device::native::check(STRIX_UPLOAD_RT(EventCreateWithFlags)(&event_, STRIX_UPLOAD_RT(EventDisableTiming)),
                              "create resident upload event");
        void* address = nullptr;
#if defined(__HIPCC__)
        const auto status = hipHostMalloc(&address, capacity * sizeof(T), hipHostMallocDefault);
#else
        const auto status = cudaMallocHost(&address, capacity * sizeof(T));
#endif
        if (status != STRIX_UPLOAD_RT(Success)) {
            (void)STRIX_UPLOAD_RT(EventDestroy)(event_);
            device::native::check(status, "allocate resident upload storage");
        }
        staging_ = static_cast<T*>(address);
        std::uninitialized_default_construct_n(staging_, capacity_);
    }

    ResidentUpload(const ResidentUpload&) = delete;
    ResidentUpload& operator=(const ResidentUpload&) = delete;

    ~ResidentUpload() {
        // A submission error can leave DMA in flight without a usable event.
        const auto status = uncertain_ ? STRIX_UPLOAD_RT(StreamSynchronize)(stream_) :
                            pending_ ? STRIX_UPLOAD_RT(EventSynchronize)(event_) : STRIX_UPLOAD_RT(Success);
        (void)STRIX_UPLOAD_RT(EventDestroy)(event_);
        if (status != STRIX_UPLOAD_RT(Success)) return;
#if defined(__HIPCC__)
        (void)hipHostFree(staging_);
#else
        (void)cudaFreeHost(staging_);
#endif
    }

    void publish(std::span<const T> source, T* destination) {
        if (source.empty() || source.size() > capacity_ || !destination)
            throw std::invalid_argument("invalid resident upload span");
        if (pending_ && !uncertain_) {
            const auto status = STRIX_UPLOAD_RT(EventQuery)(event_);
            if (status == STRIX_UPLOAD_RT(Success)) pending_ = false;
            else if (status != STRIX_UPLOAD_RT(ErrorNotReady)) device::native::check(status, "query resident upload");
        }
        if (pending_ || uncertain_) {
            using Block = resident_upload_detail::Block<T>;
            while (!source.empty()) {
                const auto part = source.first(std::min(source.size(), std::size_t{Block::capacity}));
                Block block{};
                std::copy(part.begin(), part.end(), block.values);
                resident_upload_detail::upload<<<1U, 128U, 0U, stream_>>>(destination, block,
                                                                         static_cast<unsigned>(part.size()));
                device::native::check(STRIX_UPLOAD_RT(GetLastError)(), "submit resident upload snapshot");
                destination += part.size();
                source = source.subspan(part.size());
            }
            return;
        }
        std::copy(source.begin(), source.end(), staging_);
        uncertain_ = true;
        device::native::copy(destination, staging_, source.size_bytes(), device::native::host_to_device, stream_);
        device::native::check(STRIX_UPLOAD_RT(EventRecord)(event_, stream_), "record resident upload");
        pending_ = true;
        uncertain_ = false;
    }

private:
    std::size_t capacity_;
    device::native::Stream stream_;
    STRIX_UPLOAD_RT(Event_t) event_{};
    T* staging_{};
    bool pending_{};
    bool uncertain_{};
};

}  // namespace strix::serve

#undef STRIX_UPLOAD_RT
