#pragma once
#include <cstdint>
#include <optional>

namespace strix {
// Whether system RAM is a pool of its own next to the GPU's memory. On Windows the firmware sets the GPU's
// dedicated memory aside, and Windows sees and allocates only the rest. On a Linux UMA node host and device
// allocations share one pool, which /proc/meminfo describes (strix/linux_uma_observation.hpp).
// Where the pools are separate, the model lives in the GPU pool (hip_model_copy_all_mode in
// strix/hip_model_residency.hpp; the options that would leave part of it registered are refused, see
// separate_pool_residency_refusal in apps/qwen_effective_config.hpp) and host-only items are priced against
// the host pool.
[[nodiscard]] constexpr bool host_memory_is_separate_pool() noexcept {
#if defined(_WIN32)
    return true;
#else
    return false;
#endif
}
// The RAM available to new allocations in a separate host pool (Windows: GlobalMemoryStatusEx, ullAvailPhys).
// Unknown (nullopt) when the query fails, and always where host and GPU share one pool.
[[nodiscard]] std::optional<std::uint64_t> separate_host_memory_available() noexcept;
// One reading of a separate host pool for an admission that must know its bounds (the prefix state cache, whose
// payload is pinned host memory). total is the RAM the system sees. available is what a new allocation can take:
// the smaller of the available RAM and the commit the process may still charge (Windows: ullAvailPhys and
// ullAvailPageFile, which already follows a commit limit set on the process).
// limits_known is the proof the Linux fit takes from the cgroup hierarchy: false when the process runs in a job
// object that limits memory (job, process or working-set limit) or when the job cannot be read. Such a bound is
// not intersected here; the admission declines instead.
// observation_identity is nonzero and unique per reading; steady_ns is its steady-clock time.
struct SeparateHostPool {
    std::uint64_t total = 0, available = 0;
    bool limits_known = false;
    std::uint64_t observation_identity = 0, steady_ns = 0;
};
// Unknown (nullopt) when the query fails, and always where host and GPU share one pool.
[[nodiscard]] std::optional<SeparateHostPool> observe_separate_host_pool() noexcept;
} // namespace strix
