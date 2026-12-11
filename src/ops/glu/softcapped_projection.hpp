#pragma once

#include "ops/glu/glu.hpp"
#include "strix/attn/group_indexer.hpp"

#include <cstddef>

namespace strix::ops::glu {

// Tight BF16 row stores of the two projection sums, followed by the existing
// BF16 GLU store. The intermediate conversions are numerical boundaries.
template <class Math>
struct SoftcappedProjection {
    float gate_cap;
    float up_cap;

#if defined(__HIPCC__)
    __host__ __device__
#endif
    void operator()(float* output, std::size_t column, float gate, float up) const {
        output[column] = softcapped_swiglu<Math, Round::bf16>(
            attn::group_indexer::bf16_round(gate), attn::group_indexer::bf16_round(up), gate_cap, up_cap);
    }
};

}  // namespace strix::ops::glu
