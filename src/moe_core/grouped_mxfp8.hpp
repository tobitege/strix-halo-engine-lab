#pragma once

#include "moe_core/grouped_microscaled_rows.hpp"

namespace strix::moe_core::grouped_mxfp8 {

inline constexpr unsigned kRows = 32U, kOutputs = 16U, kGroup = 32U;

inline bool fits(const grouped_microscaled::Args& args) {
    return grouped_microscaled::fits_args(args, kGroup, kOutputs) && args.max_tile_rows != 0U &&
           args.rebase_from == nullptr && args.rebase_to == nullptr && args.pair_rows == nullptr;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline int activation_exponent(float amax) noexcept {
    using namespace weight::scalar_float;
    const float unit = amax / 448.0F;
    if (unit < pow2f(-126)) return -126;
    const int e = log2_ceil_positive_normal(unit);
    return e < 127 ? e : 127;
}

}  // namespace strix::moe_core::grouped_mxfp8
