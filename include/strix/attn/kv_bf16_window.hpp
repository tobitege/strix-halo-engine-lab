#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_WINDOW_HD __host__ __device__
#else
#define STRIX_KV_WINDOW_HD
#endif

namespace strix::attn {

// Absolute tiles that overlap the sink or the recent window read both BF16 planes.
// Each query row has its own last key, independent of how many rows share the launch.
struct KvBf16Window {
    unsigned head = 256U;
    unsigned tail = 256U;

    STRIX_KV_WINDOW_HD constexpr bool reads_bf16(std::uint64_t begin, std::uint64_t last, unsigned tile) const {
        if (begin > last)
            return false;
        return begin < head || (tail != 0U && last - begin < std::uint64_t(tile) + tail - 1U);
    }
};

}  // namespace strix::attn

#undef STRIX_KV_WINDOW_HD
