#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>

namespace strix::cuda_core::launch_smem {

using Context = std::optional<unsigned long long>;

inline Context current_context() {
#if CUDART_VERSION >= 12050
    // Resolve through cudart to keep the runtime-only link contract.
    static const auto get_id = []() -> decltype(&cuCtxGetId) {
        void* entry = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuCtxGetId", &entry, 12000U, cudaEnableDefault) != cudaSuccess)
            return nullptr;
        return reinterpret_cast<decltype(&cuCtxGetId)>(entry);
    }();
    unsigned long long id = 0;
    if (get_id && get_id(nullptr, &id) == CUDA_SUCCESS) return id;
#endif
    return std::nullopt;
}

inline cudaError_t set_ceiling(const void* kernel, int bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

namespace detail {

struct Limits {
    std::shared_mutex mutex;
    std::map<std::pair<unsigned long long, const void*>, int> entries;
};

inline Limits& limits() {
    static Limits cache;
    return cache;
}

}  // namespace detail

// The null symbol caches the device budget. Other keys cache a symbol's
// configured limit. A CUDA context reset always gets a different key.
template <class Setup>
cudaError_t context_value(Context context, const void* kernel, Setup setup, int& bytes) {
    if (!context) return setup(bytes);

    auto& cache = detail::limits();
    const auto key = std::pair{*context, kernel};
    {
        const std::shared_lock lock(cache.mutex);
        const auto found = cache.entries.find(key);
        if (found != cache.entries.end()) {
            bytes = found->second;
            return cudaSuccess;
        }
    }

    const std::lock_guard lock(cache.mutex);
    if (const auto found = cache.entries.find(key); found != cache.entries.end()) {
        bytes = found->second;
        return cudaSuccess;
    }
    const auto status = setup(bytes);
    if (status == cudaSuccess) cache.entries.emplace(key, bytes);
    return status;
}

}  // namespace strix::cuda_core::launch_smem
