#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KQUANT_SCALE_INLINE __device__ __forceinline__
#else
#define STRIX_KQUANT_SCALE_INLINE inline
#endif

namespace strix::moe_core {

// The first word of a K256 header carries the same two binary16 scales for
// each of its four consecutive K64 steps. Each lane owns its own scales.
struct KQuantHeaderScales {
    float d{};
    float dm{};

    template<class Widen>
    STRIX_KQUANT_SCALE_INLINE void refresh(unsigned step_in_block, std::uint32_t header, Widen widen) {
        if (step_in_block == 0U) {
            d = widen(static_cast<std::uint16_t>(header));
            dm = widen(static_cast<std::uint16_t>(header >> 16U));
        }
    }
};

} // namespace strix::moe_core

#undef STRIX_KQUANT_SCALE_INLINE
