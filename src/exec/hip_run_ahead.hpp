#pragma once

#include "strix/hip_check.hpp"
#include "strix/exec/run_ahead.hpp"

#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace strix::exec {

class HipRunAhead {
public:
    template <class... Work>
    void submit_and_retire(Work&... work) {
        int device{};
        hip_check(hipGetDevice(&device), "run-ahead: current device");
        auto select = [&] {
            if (device != worker_device_) {
                hip_check(hipSetDevice(device), "run-ahead: select device");
                worker_device_ = device;
            }
        };
        submitter_.submit_and_retire(select, work...);
    }

private:
    int worker_device_ = -1;
    RunAheadSubmitter submitter_;
};

template <class T>
class HipPinnedObject {
    static_assert(std::is_trivial_v<T>);
public:
    explicit HipPinnedObject(unsigned flags = hipHostMallocDefault) {
        void* address{};
        hip_check(hipHostMalloc(&address, sizeof(T), flags), "run-ahead: allocate pinned object");
        value_ = std::construct_at(static_cast<T*>(address));
    }

    ~HipPinnedObject() { (void)hipHostFree(value_); }
    HipPinnedObject(const HipPinnedObject&) = delete;
    HipPinnedObject& operator=(const HipPinnedObject&) = delete;

    [[nodiscard]] T* get() noexcept { return value_; }

private:
    T* value_ = nullptr;
};

// One host producer publishes a monotonically increasing watermark for
// already-pinned inputs. Reset is legal after the device has retired them.
class HipHostReady {
public:
    HipHostReady() {
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_.get(), 0),
                  "run-ahead: map host readiness word");
    }

    void publish(std::uint64_t sequence) noexcept {
        std::atomic_ref<std::uint64_t>(*host_.get()).store(sequence, std::memory_order_release);
    }

    void wait_on_stream(hipStream_t stream, std::uint64_t sequence) const {
        hip_check(hipStreamWaitValue64(stream, device_, sequence, hipStreamWaitValueGte, ~std::uint64_t{0}),
                  "run-ahead: stream wait for host input");
    }

private:
    HipPinnedObject<std::uint64_t> host_{hipHostMallocMapped | hipHostMallocCoherent};
    std::uint64_t* device_ = nullptr;
};

}  // namespace strix::exec
