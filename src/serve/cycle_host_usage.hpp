#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

namespace strix::serve {

struct CycleHostUsage {
    // -1 marks an unavailable counter, including a failed sample.
    long long majflt = -1, minflt = -1, nivcsw = -1;
    long long process_page_faults = -1, thread_context_switches = -1;
};

#if defined(_WIN32)
class ThreadDispatchProfile {
public:
    ThreadDispatchProfile() noexcept {
        HANDLE data = nullptr;
        if (EnableThreadProfiling(GetCurrentThread(), THREAD_PROFILING_FLAG_DISPATCH, 0, &data) == ERROR_SUCCESS)
            data_ = data;
    }
    ThreadDispatchProfile(const ThreadDispatchProfile&) = delete;
    ThreadDispatchProfile& operator=(const ThreadDispatchProfile&) = delete;

    ~ThreadDispatchProfile() {
        if (data_) DisableThreadProfiling(data_);
    }

    [[nodiscard]] long long switches() const noexcept {
        PERFORMANCE_DATA data{};
        data.Size = static_cast<WORD>(sizeof(data));
        data.Version = PERFORMANCE_DATA_VERSION;
        if (!data_ || ReadThreadProfilingData(data_, READ_THREAD_PROFILING_FLAG_DISPATCHING, &data) != ERROR_SUCCESS)
            return -1;
        return data.ContextSwitchCount;
    }

private:
    HANDLE data_ = nullptr;
};
#endif

[[nodiscard]] inline CycleHostUsage sample_cycle_host_usage() noexcept {
    CycleHostUsage sample;
#if defined(_WIN32)
    thread_local const ThreadDispatchProfile dispatch;
    PROCESS_MEMORY_COUNTERS memory{};
    memory.cb = static_cast<DWORD>(sizeof(memory));
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, memory.cb))
        sample.process_page_faults = memory.PageFaultCount;
    sample.thread_context_switches = dispatch.switches();
#elif defined(__linux__)
    rusage usage{};
    if (getrusage(RUSAGE_THREAD, &usage) == 0) {
        sample.majflt = usage.ru_majflt;
        sample.minflt = usage.ru_minflt;
        sample.nivcsw = usage.ru_nivcsw;
    }
#endif
    return sample;
}

[[nodiscard]] inline CycleHostUsage cycle_host_usage_delta(const CycleHostUsage& begin,
                                                            const CycleHostUsage& end) noexcept {
    const auto delta = [](long long first, long long last) {
        return first >= 0 && last >= first ? last - first : -1;
    };
    CycleHostUsage result{delta(begin.majflt, end.majflt), delta(begin.minflt, end.minflt),
                          delta(begin.nivcsw, end.nivcsw)};
#if defined(_WIN32)
    const auto dword_delta = [](long long first, long long last) -> long long {
        if (first < 0 || last < 0) return -1;
        return static_cast<DWORD>(last) - static_cast<DWORD>(first);
    };
    result.process_page_faults = dword_delta(begin.process_page_faults, end.process_page_faults);
    result.thread_context_switches = dword_delta(begin.thread_context_switches, end.thread_context_switches);
#endif
    return result;
}

}  // namespace strix::serve
