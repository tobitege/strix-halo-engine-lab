#include "strix/host_memory_pool.hpp"

#include <iostream>
#include <string>

int main() {
    const auto available = strix::separate_host_memory_available();
    // A separate host pool reports its available RAM; a shared pool has no observation of its own.
    if (available.has_value() != strix::host_memory_is_separate_pool() || (available && *available == 0U)) {
        std::cerr << "FAIL: the host pool observation does not match the platform's memory model\n";
        return 1;
    }
    // The bounded reading for cache admission: only where the pool is separate, consistent, and a new identity
    // and a later (or equal) steady time per reading.
    const auto first = strix::observe_separate_host_pool();
    const auto second = strix::observe_separate_host_pool();
    if (first.has_value() != strix::host_memory_is_separate_pool() || second.has_value() != first.has_value()) {
        std::cerr << "FAIL: the bounded host pool reading does not match the platform's memory model\n";
        return 1;
    }
    if (first && (!first->total || first->available > first->total || !first->observation_identity ||
            second->observation_identity == first->observation_identity || second->steady_ns < first->steady_ns)) {
        std::cerr << "FAIL: the bounded host pool reading is inconsistent\n";
        return 1;
    }
    std::cout << "host memory: " << (available ? "separate pool, available bytes " + std::to_string(*available)
                                               : std::string("one pool shared with the GPU")) << '\n';
    if (first) std::cout << "host pool: total " << first->total << " available " << first->available
                         << " limits " << (first->limits_known ? "known" : "unknown") << '\n';
}
