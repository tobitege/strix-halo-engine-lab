#pragma once

#include "strix/weight/host_lowbit.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace strix::core::weight_decode {

// One RGBA32 texel holds the 16 consecutive codes of a 4x4 weight tile as
// biased bytes. Scales remain in the original q4_g64 rows. A texture uses
// integer point reads with no normalized conversion or interpolation.
struct Q4TextureLayout {
    using Storage = weight::Q4G64Storage;
    unsigned inputs{}, rows{};
    static constexpr unsigned kCodesPerWord = 4U;
    static constexpr unsigned kCodesPerTexel = 16U;

    [[nodiscard]] constexpr unsigned width() const { return inputs / kCodesPerTexel; }
    [[nodiscard]] constexpr unsigned words_per_row() const { return inputs / kCodesPerWord; }
    [[nodiscard]] constexpr std::size_t packed_row_bytes() const {
        return static_cast<std::size_t>(Storage::row_bytes(inputs));
    }
    [[nodiscard]] constexpr bool valid() const {
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        return inputs != 0U && inputs % Storage::elements == 0U && rows != 0U &&
               std::size_t{inputs} <= limit / rows;
    }
    [[nodiscard]] constexpr std::size_t words() const { return std::size_t{rows} * words_per_row(); }
};

// Each weight row is one image scanline. Four adjacent words make one texel.
inline bool pack_q4_texture(Q4TextureLayout layout, std::span<const std::uint8_t> packed,
                            std::span<std::uint32_t> texels) {
    using Storage = Q4TextureLayout::Storage;
    if (!layout.valid() || packed.size() != layout.rows * layout.packed_row_bytes() ||
        texels.size() != layout.words()) return false;
    for (unsigned r = 0; r < layout.rows; ++r) {
        const auto* row = packed.data() + r * layout.packed_row_bytes();
        for (unsigned x = 0; x < layout.words_per_row(); ++x) {
            const unsigned k = x * layout.kCodesPerWord;
            const auto* block = row + (k / Storage::elements) * Storage::bytes;
            std::uint32_t texel = 0;
            for (unsigned i = 0; i < layout.kCodesPerWord; ++i) {
                const auto code = static_cast<unsigned>(Storage::code(block, k % Storage::elements + i) + 8);
                texel |= code << (8U * i);
            }
            texels[std::size_t{r} * layout.words_per_row() + x] = texel;
        }
    }
    return true;
}

#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__
#endif
inline constexpr int q4_texture_code(std::uint32_t texel, unsigned lane) {
    return static_cast<int>((texel >> (8U * lane)) & 255U) - 8;
}

}  // namespace strix::core::weight_decode
