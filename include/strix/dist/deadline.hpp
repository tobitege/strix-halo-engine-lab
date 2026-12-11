#pragma once
#include <chrono>

namespace strix::dist {

// Stop wins over a ready flag after terminal failure. Checking the clock in
// batches keeps it off the successful hot path after the first poll.
template<class Ready, class Stop, class Pause>
bool wait_until(std::chrono::steady_clock::time_point deadline, Ready ready, Stop stop, Pause pause) {
    for (unsigned poll = 0;; ++poll) {
        if (stop()) return false;
        if (ready()) return true;
        if ((poll & 1023U) == 0 && std::chrono::steady_clock::now() >= deadline) return false;
        pause();
    }
}

}  // namespace strix::dist
