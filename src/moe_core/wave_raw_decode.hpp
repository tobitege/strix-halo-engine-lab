#pragma once
// Raw-word decoders of the moe-wave-rows loads-ahead trait (src/moe_core/hip_moe_wave_rows.inc). The loads-ahead form
// first copies every chunk's weight bytes of a row into registers (whole words, all chunks issued before the first
// FMA) and decodes them afterwards. These helpers turn those words into the same integers the byte-wise decoders
// produce (k_group_factors and q51_wave_chunk's per-position code), so each weight keeps the incumbent's float
// expression and the bits do not change. Backend neutral: host tests (tests/moe_wave_decode_tests.cpp) check them
// against the byte-wise GGML forms exhaustively.
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_WAVE_RAW_HD __host__ __device__ __forceinline__
#else
#define STRIX_WAVE_RAW_HD inline
#endif

namespace strix::moe_core::wave_raw {

// Q4_K / Q5_K group factors from the three scale bytes a group can read: b0 = scales[g & 3], b1 = scales[(g & 3) + 4],
// b2 = scales[(g & 3) + 8]. Equals k_group_factors(scales, g): g < 4 reads scales[g], scales[g + 4]; g >= 4 reads
// scales[g + 4], scales[g - 4], scales[g].
STRIX_WAVE_RAW_HD constexpr void kquant_group_factors(std::uint32_t b0, std::uint32_t b1, std::uint32_t b2,
    std::uint32_t group, std::uint32_t& scale, std::uint32_t& minimum) {
    if (group < 4U) {
        scale = b0 & 63U;
        minimum = b1 & 63U;
    } else {
        scale = (b2 & 15U) | ((b0 >> 6U) << 4U);
        minimum = (b2 >> 4U) | ((b1 >> 6U) << 4U);
    }
}

// Q5_1 five-bit code of in-block position p (0..31) from the 8 code bytes a lane loads at qs + (first % 16), with
// first = p - j (first % 8 == 0, j < 8), and the 32-bit little-endian qh word: low nibble of qs[p % 16] for p < 16,
// high nibble for p >= 16, plus bit p of qh as bit 4.
STRIX_WAVE_RAW_HD constexpr std::uint32_t q51_code(std::uint64_t codes, std::uint32_t qh, std::uint32_t first,
    std::uint32_t j) {
    const auto byte = static_cast<std::uint32_t>(codes >> (8U * j)) & 255U;
    const auto position = first + j;
    const auto low = position < 16U ? byte & 15U : byte >> 4U;
    return low | (((qh >> position) & 1U) << 4U);
}

}  // namespace strix::moe_core::wave_raw
