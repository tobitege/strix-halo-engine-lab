#pragma once

#include "common.cuh"
#include "strix/serve/resident_tail.hpp"

namespace strix::cuda_core::resident_tail {

// Every block enters before any dependent access, including descriptor loads and scratch writes.
// Release after the wait so a chain of small tail kernels does not all take up residency at once.
__device__ __forceinline__ PdlWaited enter() {
    const PdlWaited waited = pdl_wait();
    pdl_trigger();
    return waited;
}

template <class... KArgs, class... Args>
cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    return launch_pdl_smem_if(serve::resident_tail_overlap_enabled(), kernel, grid, block, 0, stream, args...);
}

// A regular-launch arm must also suppress outgoing triggers to legacy PDL consumers.
__device__ __forceinline__ void enter_if(bool requested) {
    if (requested) (void)enter();
}

template <class... KArgs, class... Args>
cudaError_t launch_step(void (*kernel)(KArgs...), dim3 grid, dim3 block, std::size_t bytes,
                        cudaStream_t stream, Args... args) {
    const bool requested = serve::resident_tail_overlap_enabled();
    return launch_pdl_smem_if(requested, kernel, grid, block, bytes, stream, args..., requested);
}

// Some kernels already express ordered and dependent entry as template traits.
template <class... KArgs, class... Args>
cudaError_t launch_variants(void (*ordered)(KArgs...), void (*dependent)(KArgs...),
                            dim3 grid, dim3 block, std::size_t bytes, cudaStream_t stream, Args... args) {
    if (serve::resident_tail_overlap_enabled() && !explicit_graph_edges && pdl_enabled())
        return launch_pdl_smem(dependent, grid, block, bytes, stream, args...);
    return launch_pdl_smem_if(false, ordered, grid, block, bytes, stream, args...);
}

} // namespace strix::cuda_core::resident_tail
