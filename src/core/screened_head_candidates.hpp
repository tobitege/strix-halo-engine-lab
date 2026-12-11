#pragma once

#include "strix/weight/decoder_format.hpp"
#include "strix/lowprec/q6p32.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::core::screened_head_candidates {

using Format = ::strix::weight::DecoderFormat;

struct View {
    const std::uint8_t* data{};
    const float* scales{};
    Format format = Format::none;
    bool tiled{};
};

constexpr std::size_t row_bytes(Format format, unsigned width) noexcept {
    switch (format) {
        case Format::int8_row: return width;
        case Format::q6p32: return static_cast<std::size_t>(q6p::q6p32_bytes(1U, width));
        case Format::none: return 0U;
        default: break;
    }
    return 0U;
}

inline bool valid(View view, unsigned width) noexcept {
    if (!view.data || width == 0U || width % 32U != 0U) return false;
    return view.format == Format::int8_row ? !view.tiled && view.scales != nullptr &&
        reinterpret_cast<std::uintptr_t>(view.scales) % alignof(float) == 0U :
        view.format == Format::q6p32 && view.scales == nullptr;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_HEAD_CANDIDATE_HD __host__ __device__ inline
#else
#define STRIX_HEAD_CANDIDATE_HD inline
#endif

STRIX_HEAD_CANDIDATE_HD int int8_code(std::uint8_t bits) noexcept {
    return static_cast<int>(bits ^ 128U) - 128;
}

#undef STRIX_HEAD_CANDIDATE_HD

// Warps of one rescore block: each warp rescores one candidate row at a time. The launch geometry of both backends
// (screened_head_plan::kPackedPass2Threads) and the kernels' launch bounds come from this value.
inline constexpr unsigned kRescoreWaves = 4U;

#if defined(__CUDACC__) || defined(__HIPCC__)
// kRescoreWaves waves per block, one candidate per wave. Overflow replays the
// complete packed image through the same arithmetic and the usual pick.
template <Format Kind, bool Tiled = false, class Sum, class Transform>
__device__ __forceinline__ void rescore(View view, unsigned width, unsigned rows, unsigned capacity,
    const float* input, float* output, const std::uint32_t* ids, unsigned count, Sum sum, Transform transform) {
    const bool all = count > capacity;
    const unsigned n = all ? rows : count;
    const unsigned lane = threadIdx.x % 32U;
    for (unsigned i = blockIdx.x * kRescoreWaves + threadIdx.x / 32U; i < n; i += gridDim.x * kRescoreWaves) {
        const unsigned row = all ? i : ids[i];
        float dot = 0.0F;
        if constexpr (Kind == Format::int8_row) {
            const auto* codes = view.data + std::size_t{row} * width;
            for (unsigned k = lane; k < width; k += 32U)
                dot = __fmaf_rn(static_cast<float>(int8_code(codes[k])), weight::scalar_float::bf16_round(input[k]), dot);
            dot = __fmul_rn(sum(dot), view.scales[row]);
        } else {
            const auto* codes = view.data + std::size_t{row} * (width / 32U) * 26U;
            for (unsigned k = lane; k < width; k += 32U) {
                const auto w = Tiled ? lowprec::w6::tiled_scalar_value(view.data, width, row, k)
                                     : lowprec::w6::scalar_value(codes, width, k);
                dot = __fmaf_rn(w, weight::scalar_float::bf16_round(input[k]), dot);
            }
            dot = sum(dot);
        }
        if (lane == 0U) output[i] = transform(dot);
    }
}
#endif

} // namespace strix::core::screened_head_candidates
