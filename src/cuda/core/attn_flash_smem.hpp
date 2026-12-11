#pragma once

#include "launch_smem.hpp"
#include "strix/env_flags.hpp"

namespace strix::cuda_core::flash_smem {

namespace detail {

inline bool cache_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_FLASH_SMEM_CACHE", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace detail

using launch_smem::set_ceiling;

// Each symbol has one ceiling for its lifetime in a CUDA context. Context
// IDs also distinguish a primary context destroyed and recreated by reset.
template <class Kernel, class Setup>
cudaError_t context_ceiling(Kernel kernel, Setup setup, int& bytes) {
    const auto symbol = reinterpret_cast<const void*>(kernel);
    if (!symbol) return setup(bytes);
    return launch_smem::context_value(launch_smem::current_context(), symbol, setup, bytes);
}

// Leave space for the 1 KiB per CTA that CUDA reserves on newer images.
// At the 48 KiB boundary keep the same explicit ceiling as above it.
// Explicit program preparation also validates the image before enqueue.
template <int Bytes, class Kernel>
cudaError_t reserve(Kernel kernel, bool validate = false) {
    const auto symbol = reinterpret_cast<const void*>(kernel);
    if (!detail::cache_enabled()) return set_ceiling(symbol, Bytes);
    if constexpr (Bytes <= 47 * 1024)
        if (!validate) return cudaSuccess;
    int ceiling = 0;
    return context_ceiling(kernel, [symbol](int& size) {
        size = Bytes;
        return set_ceiling(symbol, size);
    }, ceiling);
}

}  // namespace strix::cuda_core::flash_smem
