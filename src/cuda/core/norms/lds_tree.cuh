#pragma once

#include <cuda_runtime.h>

namespace strix::cuda::core::row_math {

// Lane-strided partials are combined by halving the active lanes at each level.
// OrderedReuse completes all reads from the tree before the caller reuses it.
template <unsigned L, bool OrderedReuse = true>
__device__ float lds_tree(float* s, float a) {
    const unsigned l = threadIdx.x;
    s[l] = a;
    __syncthreads();
    for (unsigned h = L / 2; h; h /= 2) {
        if (l < h) s[l] += s[l + h];
        __syncthreads();
    }
    const float sum = s[0];
    if constexpr (OrderedReuse) __syncthreads();
    return sum;
}

}  // namespace strix::cuda::core::row_math
