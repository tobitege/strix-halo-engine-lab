#pragma once
#include <hip/hip_runtime.h>

#include "strix/dist/deadline.hpp"

#include <thread>

namespace strix::xport {

// A stalled stream may still address the channel's allocations. Only a
// successful query proves they can be freed.
inline bool stream_retired(hipStream_t stream, std::chrono::steady_clock::time_point deadline) {
    auto status = hipStreamQuery(stream);
    return dist::wait_until(deadline, [&] { return status == hipSuccess; },
        [&] { return status != hipSuccess && status != hipErrorNotReady; },
        [&] {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            status = hipStreamQuery(stream);
        });
}

}  // namespace strix::xport
