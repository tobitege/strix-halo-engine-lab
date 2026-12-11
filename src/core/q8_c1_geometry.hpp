#pragma once

#include <cstdint>

namespace strix::core::q8_c1 {

inline constexpr unsigned lanes = 32U;
inline constexpr unsigned leaves = 8U;
inline constexpr unsigned group_features = lanes * leaves;
inline constexpr unsigned block_features = 32U;
inline constexpr unsigned block_bytes = 34U;
inline constexpr unsigned group_bytes = group_features / block_features * block_bytes;
inline constexpr unsigned rows_per_wave = 2U;
inline constexpr unsigned split_waves = 4U;
inline constexpr unsigned split_leaves = leaves / split_waves;
inline constexpr unsigned hc_split_rows = 2U;
inline constexpr unsigned hc_ordered_rows = 4U;

constexpr bool wide_rows(std::uint64_t width, std::uintptr_t weights) {
    return width != 0U && width % group_features == 0U && weights != 0U && weights % 16U == 0U;
}

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_Q8_C1_HD __host__ __device__
#else
#define STRIX_Q8_C1_HD
#endif

STRIX_Q8_C1_HD constexpr unsigned blocks_for(unsigned outputs, unsigned rows_per_block) {
    return outputs / rows_per_block + static_cast<unsigned>(outputs % rows_per_block != 0U);
}

STRIX_Q8_C1_HD constexpr std::uint64_t output_row(unsigned block, unsigned waves, unsigned wave) {
    return (static_cast<std::uint64_t>(block) * waves + wave) * rows_per_wave;
}

STRIX_Q8_C1_HD constexpr unsigned split_leaf(unsigned wave, unsigned local) {
    return wave * split_leaves + local;
}

struct CodeWindow {
    unsigned offset;
    unsigned shift;
    bool at_end;
};

struct PackedCodes {
    std::uint32_t lo, hi;

    STRIX_Q8_C1_HD constexpr int code(unsigned i) const {
        const auto word = i < 4U ? lo : hi;
        const auto byte = (word >> (8U * (i % 4U))) & 255U;
        return static_cast<int>(byte ^ 128U) - 128;
    }
};

// Complete 272-byte groups make every vector load fit inside its own row,
// including the last code quartet. The AMD vector has dword alignment.
template <unsigned Codes>
STRIX_Q8_C1_HD constexpr CodeWindow code_window(unsigned group_feature) {
    static_assert(Codes == 4U || Codes == 8U);
    constexpr unsigned bytes = 2U * Codes;
    const unsigned code = group_feature / block_features * block_bytes + 2U + group_feature % block_features;
    const unsigned dword = code & ~3U;
    const bool at_end = dword > group_bytes - bytes;
    const unsigned offset = at_end ? group_bytes - bytes : dword;
    return {offset, (code % 4U) * 8U, at_end};
}

STRIX_Q8_C1_HD constexpr std::uint32_t join_dwords(std::uint32_t lo, std::uint32_t hi, unsigned shift) {
    return shift == 0U ? lo : (lo >> shift) | (hi << (32U - shift));
}

template <unsigned Codes, class Words>
STRIX_Q8_C1_HD constexpr PackedCodes unpack_codes(CodeWindow window, const Words& words) {
    static_assert(Codes == 4U || Codes == 8U);
    if constexpr (Codes == 4U) {
        return {window.at_end ? words[1] : join_dwords(words[0], words[1], window.shift), 0U};
    } else {
        if (window.at_end) return {words[2], words[3]};
        return {join_dwords(words[0], words[1], window.shift),
                join_dwords(words[1], words[2], window.shift)};
    }
}

// Rank 256 Q8 up has 17 full 16-byte stripe positions per lane. Finish
// the two full eight-load batches with one load, with no clamping/reloads.
struct HcUpStage {
    static constexpr unsigned rank = 256U;
    static constexpr unsigned load_bytes = 16U;
    static constexpr unsigned depth = 8U;
    static constexpr unsigned words = block_bytes * rank / (load_bytes * lanes);
    static_assert(words == 2U * depth + 1U);

    STRIX_Q8_C1_HD static constexpr unsigned offset(unsigned lane, unsigned word) {
        return (lane + lanes * word) * load_bytes;
    }
};

#undef STRIX_Q8_C1_HD
} // namespace strix::core::q8_c1
