#pragma once

#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>

namespace strix::core {

// Keep a contiguous column share of a row-major device image. The temporary
// separates source and destination even when the new pitch overlaps future rows.
class HipRowCompaction {
public:
    HipRowCompaction(std::size_t bytes, hipStream_t stream) : stream_(stream) {
        std::byte* ptr = nullptr;
        hip_check_message(hipMalloc(&ptr, bytes), "row compaction scratch");
        scratch_.reset(ptr);
    }

    [[nodiscard]] const void* stage(const void* image, std::size_t bytes) {
        hip_check_message(hipMemcpyAsync(scratch_.get(), image, bytes, hipMemcpyDeviceToDevice, stream_),
                          "row compaction source");
        return scratch_.get();
    }

    void columns(void* image, std::size_t rows, std::size_t pitch, std::size_t column, std::size_t width) {
        const auto* source = static_cast<const std::byte*>(stage(image, rows * pitch));
        hip_check_message(hipMemcpy2DAsync(image, width, source + column, pitch, width, rows,
                                          hipMemcpyDeviceToDevice, stream_), "row compaction columns");
    }

    void finish() {
        hip_check_message(hipStreamSynchronize(stream_), "row compaction finish");
        hip_check_message(hipFree(scratch_.release()), "row compaction scratch release");
    }

private:
    struct Free {
        void operator()(std::byte* ptr) const noexcept { (void)hipFree(ptr); }
    };
    hipStream_t stream_;
    std::unique_ptr<std::byte, Free> scratch_;
};

}  // namespace strix::core
