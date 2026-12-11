#pragma once

#include "strix/weight/formats/scalar_float.hpp"

namespace strix::attn {

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline float query_residual(float x, float rounded) noexcept {
    // An overflowed or nonfinite primary term must not produce inf - inf
    // and introduce another NaN in the residual term.
    return (weight::scalar_float::f2u(rounded) & 0x7f800000U) == 0x7f800000U ? 0.0F : x - rounded;
}

}  // namespace strix::attn
