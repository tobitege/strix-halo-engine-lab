#pragma once

#include <cstdint>

namespace strix::device::dense_tma {

inline constexpr std::uint32_t alignment = 16;
inline constexpr std::uint32_t shared_alignment = 128;
inline constexpr std::uint32_t stage_columns = 128;
inline constexpr std::uint32_t packed_q8_stage_bytes = 4 * 34;
inline constexpr std::uint32_t shared_row_bytes = 144;
inline constexpr std::uint32_t box_rows = 128;
inline constexpr std::uint32_t max_rows = 65535U * box_rows;  // CUDA grid.y limit

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t weight_coordinate(std::uint32_t stage) {
    return stage * packed_q8_stage_bytes & ~(alignment - 1U);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t weight_shift(std::uint32_t stage) {
    return stage * packed_q8_stage_bytes & (alignment - 1U);
}

constexpr std::uint64_t weight_row_bytes(std::uint32_t width) {
    return static_cast<std::uint64_t>(width / 32U) * 34U;
}

constexpr bool valid_box(std::uint32_t bytes, std::uint32_t rows) {
    return bytes != 0U && bytes <= 256U && bytes % alignment == 0U && rows != 0U && rows <= 256U;
}

enum class Decline {
    none,
    segments,
    small_tile,
    coordinate_range,
    k_tail,
    activation_base,
    weight_base,
    row_stride,
    toolkit,
    architecture,
    encoder,
    activation_map,
    weight_map,
    count,
};

constexpr Decline validate(std::uint32_t width, std::uint32_t rows, std::uint32_t outputs,
                           std::uintptr_t weights, std::uintptr_t activations) {
    if (rows < box_rows || outputs < box_rows) return Decline::small_tile;
    // PTX tensor coordinates are signed 32-bit. Bound the extents before deriving launch origins.
    constexpr std::uint32_t max_coordinate = 0x7fffffffU;
    if (rows > max_rows || outputs > max_coordinate || weight_row_bytes(width) > max_coordinate)
        return Decline::coordinate_range;
    if (width == 0U || width % stage_columns != 0U) return Decline::k_tail;
    if (activations == 0U || activations % alignment != 0U) return Decline::activation_base;
    if (weights == 0U || weights % alignment != 0U) return Decline::weight_base;
    if (width % alignment != 0U || weight_row_bytes(width) % alignment != 0U) return Decline::row_stride;
    return Decline::none;
}

}  // namespace strix::device::dense_tma
