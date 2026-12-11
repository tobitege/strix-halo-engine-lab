#include "strix/host_memory_pool.hpp"

#if defined(_WIN32)
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#endif

namespace strix {
std::optional<std::uint64_t> separate_host_memory_available() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) && status.ullTotalPhys) return status.ullAvailPhys;
#endif
    return std::nullopt;
}
std::optional<SeparateHostPool> observe_separate_host_pool() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status) || !status.ullTotalPhys || status.ullAvailPhys > status.ullTotalPhys)
        return std::nullopt;
    SeparateHostPool pool;
    pool.total = status.ullTotalPhys;
    pool.available = std::min<std::uint64_t>(status.ullAvailPhys, status.ullAvailPageFile);
    BOOL in_job = FALSE;
    if (IsProcessInJob(GetCurrentProcess(), nullptr, &in_job)) {
        pool.limits_known = true;
        if (in_job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            constexpr DWORD memory_limits =
                JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_WORKINGSET;
            pool.limits_known = QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &limits,
                sizeof(limits), nullptr) && !(limits.BasicLimitInformation.LimitFlags & memory_limits);
        }
    }
    static std::atomic<std::uint64_t> next{1};
    pool.observation_identity = next.fetch_add(1U, std::memory_order_relaxed);
    pool.steady_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    return pool;
#else
    return std::nullopt;
#endif
}
} // namespace strix
