#pragma once

#include <hip/hip_runtime.h>
#include "strix/moe/h32.hpp"

namespace strix::moe_core::h32 {

// Each lane owns Fragment consecutive values. Higher butterfly strides
// exchange lanes and lower strides stay in the lane's registers.
template <unsigned Fragment>
__device__ __forceinline__ void butterfly(float (&v)[Fragment], unsigned first) {
    static_assert(Fragment == 1U || Fragment == 8U || Fragment == 16U);
    butterfly_fragment(v, first, [](float value, unsigned stride) {
        return __shfl_xor(value, static_cast<int>(stride), width);
    });
}

__device__ __forceinline__ float lane_value(float value, unsigned feature) {
    float fragment[1]{value};
    butterfly(fragment, feature % width);
    return fragment[0];
}

} // namespace strix::moe_core::h32
