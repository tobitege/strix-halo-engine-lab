#pragma once

#include "strix/hip_check.hpp"

#include <cstddef>
#include <memory>

namespace strix::serve {

// Retained verify hidden rows outlive the target's per-pass workspace. Copies
// and reseeds use the target stream, so no additional readback fence is needed.
class HipDraftContextRows {
public:
    [[nodiscard]] bool reserve(std::size_t rows, std::size_t width) {
        void* data = nullptr;
        const auto status = hipMalloc(&data, rows * width * sizeof(float));
        if (status == hipErrorOutOfMemory) {
            (void)hipGetLastError();
            return false;
        }
        hip_check(status, "reserve deferred draft context");
        rows_.reset(static_cast<float*>(data));
        width_ = width;
        return true;
    }

    void reset() { rows_.reset(); }

    void retain(hipStream_t stream, std::size_t row, const float* source) {
        hip_check(hipMemcpyAsync(rows_.get() + row * width_, source, width_ * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream), "retain deferred draft context");
    }

    [[nodiscard]] const float* row(std::size_t i) const noexcept { return rows_.get() + i * width_; }

private:
    struct Free {
        void operator()(float* pointer) const noexcept { (void)hipFree(pointer); }
    };
    std::unique_ptr<float, Free> rows_;
    std::size_t width_ = 0U;
};

}  // namespace strix::serve
