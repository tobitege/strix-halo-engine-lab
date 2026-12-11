#pragma once

#include "strix/weight/formats/scalar_float.hpp"

namespace strix::attn {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_IDX_HD __host__ __device__ inline
#else
#define STRIX_IDX_HD inline
#endif

// Packed indexer codes and one power-of-two scale per 32 dimensions.
STRIX_IDX_HD std::uint16_t index_key_bf16(const std::uint8_t* key, unsigned dim, unsigned width = 128U) {
    const auto packed = key[dim / 2U];
    const auto code = static_cast<std::uint8_t>((packed >> (4U * (dim % 2U))) & 15U);
    using namespace weight::scalar_float;
    return bf16_encode(e2m1(code) * e8m0(key[width / 2U + dim / 32U]));
}

STRIX_IDX_HD std::uint16_t index_query_bf16(int word, float scale, unsigned dim) {
    const int code = static_cast<int>((static_cast<std::uint32_t>(word) >> (8U * (dim % 4U))) & 255U);
    const int signed_code = code >= 128 ? code - 256 : code;
    return weight::scalar_float::bf16_encode(static_cast<float>(signed_code) * (0.5F * scale));
}

#undef STRIX_IDX_HD
}  // namespace strix::attn
