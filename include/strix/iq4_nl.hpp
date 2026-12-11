#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::iq4_nl {

inline constexpr std::size_t block_elements = 32;
inline constexpr std::size_t block_bytes = 18;

inline constexpr std::array<std::int8_t, 16> codebook{
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// Register form of the codebook for device leaves: codes 0..7 and 8..15 as the bytes of two 64-bit words, so a lookup
// is a shift and a sign extension instead of a per-lane gather from a memory table. Same int8 value as codebook[code].
[[nodiscard]] constexpr std::uint64_t codebook_word(unsigned half) noexcept {
    std::uint64_t word = 0;
    for (unsigned i = 0; i < 8U; ++i)
        word |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(codebook[8U * half + i])) << (8U * i);
    return word;
}

[[nodiscard]]
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int codebook_value(unsigned code) noexcept {
    constexpr std::uint64_t low = codebook_word(0U), high = codebook_word(1U);  // constants, no table in memory
    const std::uint64_t word = (code & 8U) ? high : low;
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8U * (code & 7U))));
}

[[nodiscard]] constexpr bool codebook_value_matches() noexcept {
    for (unsigned code = 0; code < 16U; ++code)
        if (codebook_value(code) != codebook[code]) return false;
    return true;
}
static_assert(codebook_value_matches(), "IQ4_NL register codebook differs from the table");

[[nodiscard]] float fp16_bits_to_float(
    std::uint16_t bits) noexcept;

[[nodiscard]] std::uint16_t scale_bits(
    std::span<const std::byte, block_bytes> block) noexcept;

[[nodiscard]] std::uint8_t quant_code(
    std::span<const std::byte, block_bytes> block,
    std::size_t element);

[[nodiscard]] float dequantized_value(
    std::span<const std::byte, block_bytes> block,
    std::size_t element);

void dequantize_block(
    std::span<const std::byte, block_bytes> block,
    std::span<float, block_elements> output);

}  // namespace strix::iq4_nl
