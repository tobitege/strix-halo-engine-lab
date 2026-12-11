#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_NRA_HD __host__ __device__
#else
#define STRIX_NRA_HD
#endif

namespace strix::attn::norm_rope_append {

inline constexpr unsigned lanes = 32U;
inline constexpr unsigned waves_per_block = 8U;
inline constexpr unsigned max_rotary_pairs = 64U;

// One wave per (row, head), packed across rows like the separate wave norm launch:
// wave w is row w / heads, head w % heads (no partially empty block per row).
STRIX_NRA_HD constexpr unsigned wave_blocks(unsigned rows, unsigned heads) {
    return (rows * heads + waves_per_block - 1U) / waves_per_block;
}

constexpr bool fits(unsigned rotary, unsigned key_heads, unsigned head_dim, unsigned head_stride, unsigned kv_width) {
    return rotary % (2U * lanes) == 0U && rotary / 2U <= max_rotary_pairs && rotary <= head_dim &&
        head_dim >= lanes && head_dim <= 8U * lanes && (head_dim & (head_dim - 1U)) == 0U &&
        key_heads != 0U && head_stride == head_dim && std::uint64_t{key_heads} * head_dim == kv_width;
}

STRIX_NRA_HD constexpr std::uint64_t kv_row_offset(std::uint64_t position, unsigned kv_width) {
    return position * kv_width * 2U;
}

inline constexpr unsigned journal_rows = 8U;
inline constexpr unsigned no_journal_row = ~0U;

template <unsigned Rows>
STRIX_NRA_HD constexpr unsigned journal_row(unsigned row) {
    constexpr unsigned first = Rows > journal_rows ? Rows - journal_rows : 0U;
    return row >= first && row < Rows ? row - first : no_journal_row;
}

} // namespace strix::attn::norm_rope_append

#undef STRIX_NRA_HD
