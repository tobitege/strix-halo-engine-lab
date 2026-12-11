#pragma once

#include <cstdint>

namespace strix::core::prompt_projection {

// A complete row-major Q8_0 matrix and dense FP32 activation/output views.
// Strides count floats. Two publication modes:
//   round_bf16 == false: output[r][c] = the FP32 accumulation, stored as is. bias must be null.
//   round_bf16 == true:  output[r][c] = bf16_round(accumulation + bias[c]) (bias optional), the BF16
//                        publication of the projection held in an FP32 container.
// A bias without round_bf16 is a contract violation: the view is declined (nothing is enqueued).
struct Q8Rows {
    const std::uint8_t* weights;
    const float* input;
    float* output;
    std::uint32_t width, outputs, rows, input_stride, output_stride;
    const float* bias = nullptr;
    bool round_bf16 = false;
};

// The host-checkable part of the view contract (no device or tile query): operands present,
// strides that cover a row and fit the 32-bit offsets, FP32 input rows on 16-byte boundaries,
// and the bias/publication pairing above. supports_q8_f16 adds the tile and device checks.
[[nodiscard]] inline bool view_contract(const Q8Rows& v) noexcept {
    return v.weights != nullptr && v.input != nullptr && v.output != nullptr && v.input_stride >= v.width &&
           v.input_stride <= UINT32_MAX / sizeof(float) && v.output_stride >= v.outputs && v.input_stride % 4U == 0U &&
           reinterpret_cast<std::uintptr_t>(v.input) % 16U == 0U && (v.bias == nullptr || v.round_bf16);
}

// Rows of one tile: by default views of fewer rows are declined (the caller keeps its own route). A caller whose route
// is pinned for a whole prompt (strix/prefill_dense_plan.hpp prompt_route_pin: every call of the prompt on the tile,
// whatever its rows) passes min_rows = 1: every output row is its own FP16 chain over K and a partial tile clamps its
// staged rows and stores only its own, so a row's bits do not depend on the rows of its call. Pins read kMinRows here.
inline constexpr std::uint32_t kMinRows = 256U;

[[nodiscard]] bool supports_q8_f16(const Q8Rows& rows, std::uint32_t min_rows = kMinRows);
// False means the view was declined and nothing was enqueued.
[[nodiscard]] bool try_q8_f16(const Q8Rows& rows, void* stream, std::uint32_t min_rows = kMinRows);

}  // namespace strix::core::prompt_projection
