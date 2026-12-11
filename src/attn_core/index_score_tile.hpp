#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_INDEX_TILE_HD __host__ __device__
#else
#define STRIX_INDEX_TILE_HD
#endif

namespace strix::attn_core::idx {

inline constexpr unsigned kDecodeWaves = 8U, kDecodeKeys = 32U;
inline constexpr unsigned kDecodeRows = 8U, kDecodeDim = 128U;

STRIX_INDEX_TILE_HD constexpr unsigned decode_tiles(unsigned blocks) {
    return blocks / kDecodeKeys + (blocks % kDecodeKeys != 0U ? 1U : 0U);
}

// Contiguous prefix [first, end) of this row in a tile. Zero rows carry no query storage requirement.
STRIX_INDEX_TILE_HD constexpr unsigned decode_tile_end(unsigned first, unsigned limit, unsigned blocks) {
    return blocks <= first ? first : blocks < limit ? blocks : limit;
}

STRIX_INDEX_TILE_HD constexpr unsigned decode_wave_key(unsigned first, unsigned wave, unsigned step) {
    return first + wave + kDecodeWaves * step;
}

template <unsigned Rows>
STRIX_INDEX_TILE_HD constexpr unsigned decode_live_end(const unsigned (&blocks)[Rows], unsigned first, unsigned limit) {
    unsigned end = first;
    for (unsigned row = 0; row < Rows; ++row) {
        const unsigned row_end = decode_tile_end(first, limit, blocks[row]);
        if (row_end > end) end = row_end;
    }
    return end;
}

// The consumer sees 128 keys per logical tile under both WMMA schedules.
inline constexpr unsigned kWmmaKeys = 128U, kWmmaBankKeys = kWmmaKeys / 2U;
inline constexpr unsigned kWmmaLongPrefix = 16U * 1024U;

STRIX_INDEX_TILE_HD constexpr unsigned wmma_key(unsigned tile, unsigned key) {
    return tile * kWmmaKeys + key;
}
STRIX_INDEX_TILE_HD constexpr bool wmma_use_double_buffer(bool enabled, unsigned blocks) {
    return enabled && blocks >= kWmmaLongPrefix;
}

STRIX_INDEX_TILE_HD inline float decode_leaf(float q0, float q1, float q2, float q3,
                                              float k0, float k1, float k2, float k3) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float p0 = q0 * k0, p1 = q1 * k1, p2 = q2 * k2, p3 = q3 * k3;
    return (p0 + p2) + (p1 + p3);
}

} // namespace strix::attn_core::idx

#undef STRIX_INDEX_TILE_HD
