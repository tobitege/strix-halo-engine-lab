#pragma once

#include <hip/hip_runtime.h>

namespace strix::qsa_score_launch {

// The views and device descriptors use the same private definitions in each TU.
// Keeping those types in strix's unnamed namespace retains the HIP kernel names.
void single(unsigned rows, unsigned cta_rows, bool split_loads, const void* views,
    const void* keys, bool packed, unsigned blocks, unsigned index_dim, float* maxima,
    unsigned maxima_stride, const uint2* ranges, hipStream_t stream);
void batch(const void* device_descriptors, const void* keys, bool packed, const uint2* ranges,
    unsigned index_dim, unsigned max_blocks, unsigned cta_rows, bool split_loads, unsigned count, hipStream_t stream);

} // namespace strix::qsa_score_launch
