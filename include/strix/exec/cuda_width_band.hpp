#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace strix::exec {

enum class CudaRowWeightRole : std::uint8_t { dense, head, attention };
enum class CudaRowWeightRoute : std::uint8_t { incumbent, w8a16, w8a8 };
enum class CudaDecodeRoute : std::uint8_t { incumbent, underfilled, long_context };

inline constexpr unsigned kTensorW8A16MaxRows = 16U;
inline constexpr unsigned kTensorCudaHeadW8A8MaxRows = 32U;
inline constexpr unsigned kCudaDecodeShortMaxKeys = 8191U;
inline constexpr unsigned kCudaDecodeMediumMaxKeys = 24575U;

struct CudaWidthBand {
    unsigned last;
    CudaRowWeightRoute dense, head, attention;
    CudaDecodeRoute short_decode;
};

inline constexpr std::array kCudaWidthBands{
    CudaWidthBand{1U,
        CudaRowWeightRoute::w8a16, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::w8a16, CudaDecodeRoute::underfilled},
    CudaWidthBand{kTensorW8A16MaxRows,
        CudaRowWeightRoute::w8a16, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::w8a16, CudaDecodeRoute::incumbent},
    CudaWidthBand{kTensorCudaHeadW8A8MaxRows,
        CudaRowWeightRoute::w8a8, CudaRowWeightRoute::w8a8, CudaRowWeightRoute::incumbent, CudaDecodeRoute::incumbent},
    CudaWidthBand{std::numeric_limits<unsigned>::max(),
        CudaRowWeightRoute::w8a8, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::incumbent, CudaDecodeRoute::incumbent},
};

// These bands are for width-dependent trials. Fixed resident head and
// attention policies resolve their activation formats before any pass.
// Weight routes count live rows of their own operation. Decode packing
// counts live request windows before expanding them into query rows.
[[nodiscard]] constexpr CudaWidthBand cuda_width_band(unsigned width) noexcept {
    for (const auto& band : kCudaWidthBands)
        if (width <= band.last) return band;
    return kCudaWidthBands.back();
}

struct CudaDecodeContextBand {
    unsigned last;
    unsigned key_block;
    bool use_short_width;
};

inline constexpr std::array kCudaDecodeContextBands{
    CudaDecodeContextBand{kCudaDecodeShortMaxKeys, 32U, true},
    CudaDecodeContextBand{kCudaDecodeMediumMaxKeys, 64U, false},
    CudaDecodeContextBand{std::numeric_limits<unsigned>::max(), 128U, false},
};

struct CudaDecodeBand {
    CudaDecodeRoute route;
    unsigned key_block;
};

[[nodiscard]] constexpr CudaDecodeBand cuda_width_band(unsigned requests, unsigned visible_keys) noexcept {
    for (const auto& context : kCudaDecodeContextBands) {
        if (visible_keys > context.last) continue;
        const auto route = context.use_short_width ? cuda_width_band(requests).short_decode : CudaDecodeRoute::long_context;
        return {route, context.key_block};
    }
    return {CudaDecodeRoute::incumbent, 32U};
}

[[nodiscard]] constexpr CudaRowWeightRoute tensor_cuda_row_weight_route(
    CudaRowWeightRole role, unsigned rows, bool head_all_rows = false) noexcept {
    if (rows == 0U) return CudaRowWeightRoute::incumbent;
    const auto band = cuda_width_band(rows);
    switch (role) {
        case CudaRowWeightRole::dense: return band.dense;
        case CudaRowWeightRole::head: return head_all_rows ? band.dense : band.head;
        case CudaRowWeightRole::attention: return band.attention;
    }
    return CudaRowWeightRoute::incumbent;
}

} // namespace strix::exec
