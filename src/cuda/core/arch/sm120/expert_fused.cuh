#pragma once

#include <cuda/atomic>

#include "moe_core/expert_small_m.hpp"
#include "moe_core/grouped_rows.hpp"

namespace strix::cuda::core::expert_fused {

struct DownTail {
    moe_core::grouped_rows::CombineArgs combine;
    const unsigned* token_of;
    unsigned* arrivals;
};

template <class Base, class Tail>
struct ProjectionArgs : Base {
    Tail tail;
};

// Each (token, output panel) has exactly top_k producers. A CTA contributes
// once per live sorted row. The last arrival acquires every earlier down store
// and runs the incumbent weighted combine in expert order. No CTA spins.
template <unsigned Outputs, unsigned Rows>
__device__ __forceinline__ void combine_down(const DownTail& a, std::size_t first, unsigned rows,
                                             unsigned first_output) {
    namespace small = moe_core::expert_small_m;
    namespace grouped = moe_core::grouped_rows::detail;
    __shared__ unsigned last_token[Rows];
    const unsigned panels = static_cast<unsigned>(a.combine.width) / Outputs;
    const unsigned panel = first_output / Outputs;
    __syncthreads();
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) {
        const unsigned token = a.token_of[first + r];
        const unsigned i = small::down_arrival(token, panel, panels);
        ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> arrived(a.arrivals[i]);
        const unsigned previous = arrived.fetch_add(1U, ::cuda::memory_order_acq_rel);
        last_token[r] = small::last_down_arrival(previous, a.combine.top_k) ? token : small::kMaxRows;
    }
    __syncthreads();

    for (unsigned i = threadIdx.x; i < rows * Outputs; i += blockDim.x) {
        const unsigned token = last_token[i / Outputs];
        if (token != small::kMaxRows)
            grouped::combine_column<grouped::Fp32Operand>(a.combine, {}, token, first_output + i % Outputs);
    }
}

}  // namespace strix::cuda::core::expert_fused
