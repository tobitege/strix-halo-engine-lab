#pragma once

#include "strix/attn/rounded_stage_image.hpp"
#include "strix/compact_prefill_storage.hpp"

namespace strix {

template <unsigned Rows> struct QsaRowsInputViews {
    const std::uint16_t* input[Rows];
    const void* weights[5];
    std::uint32_t first[6]; // output-row prefix of the group's matrices
    float* output[5][Rows];
    std::uint32_t count;
    unsigned compact_segments = 0;
    template <bool Compact>
    __device__ __forceinline__ RoundedStageImage image(unsigned m, unsigned r) const {
        return {output[m][r], Compact && compact_prefill_segment(compact_segments, m)};
    }
};
template <unsigned Rows>
__device__ __forceinline__ unsigned qsa_rows_matrix(const QsaRowsInputViews<Rows>& views, std::uint32_t block, std::uint32_t& row) {
    unsigned m = 0;
    while (m + 1U < views.count && block >= views.first[m + 1U]) ++m;
    row = block - views.first[m];
    return m;
}

} // namespace strix
