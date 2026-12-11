#pragma once

#include "strix/numeric/f16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_Q4_PRELUDE_HD __host__ __device__
#else
#define STRIX_Q4_PRELUDE_HD
#endif

namespace strix::attn_core::q4_kv {

inline constexpr unsigned group = 32;
inline constexpr unsigned planes = 3;
inline constexpr const char* identity = "kv-q4_0-hadamard-rne-v1";

struct Block {
    std::uint16_t scale;
    std::uint8_t codes[group / 2U];
};
static_assert(sizeof(Block) == 18U);

STRIX_Q4_PRELUDE_HD inline float magnitude(float x) {
    return weight::scalar_float::u2f(weight::scalar_float::f2u(x) & 0x7fffffffU);
}
STRIX_Q4_PRELUDE_HD inline bool finite(float x) {
    return (weight::scalar_float::f2u(x) & 0x7fffffffU) < 0x7f800000U;
}

STRIX_Q4_PRELUDE_HD inline float signed_peak(float a, float b) {
    return magnitude(b) > magnitude(a) || (magnitude(b) == magnitude(a) && b > a) ? b : a;
}

// Round codes against the FP32 peak. The stored delta is independently
// rounded to FP16 and can underflow, without affecting these code choices.
STRIX_Q4_PRELUDE_HD inline unsigned code(float x, float peak) {
    if (peak == 0.0F || !finite(x) || !finite(peak)) return 8U;
    const float quantized = (x / peak) * -8.0F + 8.5F;
    const int rounded = static_cast<int>(quantized);
    return static_cast<unsigned>(rounded < 0 ? 0 : rounded > 15 ? 15 : rounded);
}

STRIX_Q4_PRELUDE_HD inline float decode(const Block& block, unsigned i) {
    const unsigned byte = block.codes[i % (group / 2U)];
    const int nibble = static_cast<int>((byte >> (i >= group / 2U ? 4U : 0U)) & 15U);
    return static_cast<float>(nibble - 8) * numeric::f16_bits::f16_bits_to_f32(block.scale);
}

struct Plane {
    const float* input = nullptr;
    const float* rms_weight = nullptr; // null skips RMS; one width for every head
    float* transformed = nullptr;     // optional FP32 output, required for separate launches
    Block* packed = nullptr;          // contiguous [row][head][width/32]
    unsigned heads = 0;
    std::size_t row_stride = 0;       // elements between rows of input
    bool rope = false;
};

struct Args {
    Plane plane[planes]; // Q, K, V
    const float* cosine_sine = nullptr; // rows of adjacent (cos, sin) pairs
    const std::uint32_t* positions = nullptr;
    std::uint64_t first_position = 0;
    std::uint64_t rope_rows = 0;
    unsigned rows = 0, width = 0, rotary_width = 0;
    float epsilon = 0;
    unsigned* failure = nullptr; // clear before a launch; a failed row must not be published
};

inline bool valid(const Args& args, bool separate) {
    if ((args.width != 64U && args.width != 128U && args.width != 256U && args.width != 512U) ||
        args.rows == 0U || args.rows > 65535U ||
        args.rotary_width > args.width || args.rotary_width % 2U != 0U ||
        !args.failure || !finite(args.epsilon) || args.epsilon <= 0.0F)
        return false;
    bool live = false;
    for (const auto& plane : args.plane) {
        if (plane.heads == 0U) continue;
        live = true;
        if (plane.heads > 65535U) return false;
        const auto elements = std::size_t{plane.heads} * args.width;
        if (!plane.input || (!plane.transformed && !plane.packed) ||
            (separate && !plane.transformed) || plane.row_stride < elements ||
            plane.row_stride > (SIZE_MAX / sizeof(float) - elements) / args.rows ||
            elements > SIZE_MAX / sizeof(float) / args.rows ||
            (plane.transformed == plane.input && plane.row_stride != elements))
            return false;
        if (plane.rope && (!args.cosine_sine || args.rotary_width == 0U || args.rope_rows == 0U ||
            args.rope_rows > SIZE_MAX / sizeof(float) / args.rotary_width ||
            (!args.positions && (args.first_position >= args.rope_rows ||
                args.rows > args.rope_rows - args.first_position))))
            return false;
    }
    return live;
}

} // namespace strix::attn_core::q4_kv

#undef STRIX_Q4_PRELUDE_HD
