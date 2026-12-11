#pragma once

#include "attn_core/relu_score_screen_device.hpp"
#include "cuda/core/select_rows.hpp"

namespace strix::cuda::core::select {

[[nodiscard]] constexpr std::size_t screened_score_bytes(unsigned count, unsigned groups) {
    return attn_core::relu_screen::scratch_bytes(count, groups);
}

inline cudaError_t enqueue_screened_scores(AffineRows rows, unsigned count, unsigned groups, ScoreSpec spec,
                                           void* scratch, std::size_t bytes, cudaStream_t stream) {
    namespace interval = attn_core::relu_interval;
    if (!relu_index_spec(spec) || rows.stride.query != interval::heads * interval::dimensions)
        return cudaErrorInvalidValue;
    return attn_core::relu_screen::enqueue(
        {rows.base.query, rows.base.keys, rows.base.scores, rows.stride.scores,
         rows.first_position, count, groups, spec.block_width, spec.top_k}, scratch, bytes, stream);
}

} // namespace strix::cuda::core::select
