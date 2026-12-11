#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::q8_decode {

enum class Layout { native, planes4 };

struct BlockOffsets {
    std::uint64_t codes;
    std::uint64_t scale;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_Q8_DECODE_HD __host__ __device__
#else
#define STRIX_Q8_DECODE_HD
#endif

struct Matrix {
    static constexpr unsigned codes_per_block = 32U;
    static constexpr unsigned scale_bytes = 2U;
    static constexpr unsigned block_bytes = codes_per_block + scale_bytes;
    static constexpr unsigned tile_rows = 4U;

    std::uint32_t blocks;
    std::uint32_t rows;

    static Matrix from_shape(std::uint32_t width, std::uint32_t rows) {
        if (!width || width % codes_per_block || !rows ||
            static_cast<std::uint64_t>(width / codes_per_block) * rows >
                std::numeric_limits<std::size_t>::max() / block_bytes)
            throw std::invalid_argument("Q8 decode matrix has invalid dimensions");
        return {width / codes_per_block, rows};
    }

    [[nodiscard]] constexpr std::size_t bytes() const {
        return static_cast<std::size_t>(blocks) * rows * block_bytes;
    }

    [[nodiscard]] constexpr std::size_t staging_bytes() const {
        return static_cast<std::size_t>(blocks) * std::min(tile_rows, rows) * block_bytes;
    }

    [[nodiscard]] STRIX_Q8_DECODE_HD static constexpr BlockOffsets native_block(std::uint64_t index) {
        const auto scale = index * block_bytes;
        return {scale + scale_bytes, scale};
    }

    [[nodiscard]] STRIX_Q8_DECODE_HD constexpr BlockOffsets planes_block(
        std::uint32_t row, std::uint32_t block) const {
        const auto first = row & ~(tile_rows - 1U);
        const auto remaining = rows - first;
        const auto active = remaining < tile_rows ? remaining : tile_rows;
        const auto tile = static_cast<std::uint64_t>(first) * blocks * block_bytes;
        const auto index = static_cast<std::uint64_t>(block) * active + (row - first);
        return {tile + index * codes_per_block,
                tile + static_cast<std::uint64_t>(blocks) * active * codes_per_block + index * scale_bytes};
    }
};

#undef STRIX_Q8_DECODE_HD

// Replace the resident image tile by tile. The caller supplies four rows of scratch, reused
// across matrices. Copy the scale as two bytes, including signed zeros and NaN payloads.
inline void repack_in_place(Matrix matrix, std::span<std::uint8_t> weights,
                            std::span<std::uint8_t> scratch, Layout destination) {
    if (weights.size() != matrix.bytes() || scratch.size() < matrix.staging_bytes())
        throw std::invalid_argument("Q8 decode repack has an invalid extent");
    const std::less<const std::uint8_t*> before;
    if (before(weights.data(), scratch.data() + matrix.staging_bytes()) &&
        before(scratch.data(), weights.data() + weights.size()))
        throw std::invalid_argument("Q8 decode repack scratch overlaps the resident image");
    const auto row_bytes = static_cast<std::size_t>(matrix.blocks) * Matrix::block_bytes;
    for (std::uint64_t first = 0; first < matrix.rows; first += Matrix::tile_rows) {
        const auto rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(Matrix::tile_rows, matrix.rows - first));
        const auto tile_bytes = static_cast<std::size_t>(rows) * row_bytes;
        auto* tile = weights.data() + static_cast<std::size_t>(first) * row_bytes;
        std::copy_n(tile, tile_bytes, scratch.data());
        const Matrix group{matrix.blocks, rows};
        for (std::uint32_t row = 0; row < rows; ++row) {
            for (std::uint32_t block = 0; block < matrix.blocks; ++block) {
                const auto raw = Matrix::native_block(static_cast<std::uint64_t>(row) * matrix.blocks + block);
                const auto packed = group.planes_block(row, block);
                const auto read = destination == Layout::planes4 ? raw : packed;
                const auto write = destination == Layout::planes4 ? packed : raw;
                std::copy_n(scratch.data() + read.codes, Matrix::codes_per_block, tile + write.codes);
                std::copy_n(scratch.data() + read.scale, Matrix::scale_bytes, tile + write.scale);
            }
        }
    }
}

} // namespace strix::q8_decode
