#pragma once
// Load-time H32 IQ4_NL image of a stored expert matrix (any ggml_dequant format: Q4_K, Q5_K, Q6_K, Q8_0, ...): each row
// is dequantized by the format's reference arithmetic and every K32 block is encoded by moe_core::h32::encode_block, the
// rule of the converter's h32_iq4_nl pack. The image of a stored matrix is therefore the pack the converter writes from
// the same (dequantized) weights. Host only; callers compile without FP contraction.
#include "strix/ggml_dequant.hpp"
#include "strix/moe/h32.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::moe_core::h32 {

[[nodiscard]] inline std::size_t image_row_bytes(std::size_t k) { return k / width * block_bytes; }

// rows rows of k inputs, stored as ggml_type in `source` (rows x row_bytes(type, k)), into `out` (rows x image_row_bytes(k)).
inline void repack_rows(std::uint32_t ggml_type, std::span<const std::byte> source, std::size_t rows, std::size_t k,
                        std::span<std::uint8_t> out) {
    if (k == 0U || k % width) throw std::invalid_argument("H32 image: input width must be a multiple of 32");
    if (!ggml_dequant::supported(ggml_type)) throw std::invalid_argument("H32 image: stored format has no reference dequant");
    const std::size_t in_row = ggml_dequant::row_bytes(ggml_type, k), out_row = image_row_bytes(k);
    if (source.size() < rows * in_row || out.size() < rows * out_row)
        throw std::invalid_argument("H32 image: source or image span too small");
    std::vector<float> values(k);
    for (std::size_t r = 0; r < rows; ++r) {
        ggml_dequant::dequantize_row(ggml_type, source.subspan(r * in_row, in_row), values);
        std::uint8_t* row = out.data() + r * out_row;
        for (std::size_t b = 0; b < k / width; ++b) {
            float block[width];
            for (unsigned j = 0; j < width; ++j) block[j] = values[b * width + j];
            std::uint8_t encoded[block_bytes];
            encode_block(block, encoded);
            for (std::size_t j = 0; j < block_bytes; ++j) row[b * block_bytes + j] = encoded[j];
        }
    }
}

}  // namespace strix::moe_core::h32
