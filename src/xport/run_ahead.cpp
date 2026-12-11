#include "strix/dist/run_ahead.hpp"

namespace strix::dist {

void RunAheadWake::wait(std::uint64_t epoch) const noexcept {
    epoch_.wait(epoch, std::memory_order_acquire);
}

void RunAheadWake::signal() noexcept {
    epoch_.fetch_add(1U, std::memory_order_release);
    epoch_.notify_one();
}

}  // namespace strix::dist
