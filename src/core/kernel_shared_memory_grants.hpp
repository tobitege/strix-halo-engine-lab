#pragma once

#include <cstddef>
#include <map>
#include <mutex>

namespace strix::core {

// One cache per kernel. The backend sets the limit for the caller's device.
// Keep the runtime call and the recorded limit under the same lock so an older,
// smaller request cannot lower a limit another thread has already published.
class KernelSharedMemoryGrants {
public:
    template <class Set>
    auto ensure(int device, std::size_t bytes, Set set) {
        using Status = decltype(set(bytes));
        std::lock_guard lock(mutex_);
        auto& granted = limits_[device];
        if (bytes <= granted) return Status{};
        const Status status = set(bytes);
        if (status == Status{}) granted = bytes;
        return status;
    }

private:
    std::mutex mutex_;
    std::map<int, std::size_t> limits_;
};

} // namespace strix::core
