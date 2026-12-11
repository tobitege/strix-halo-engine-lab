#pragma once

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/recurrent_state_type.hpp"

#include <cstdint>
#include <limits>

namespace strix::ops::recur {

// Row and state extents are in elements. The matrix is key-major per head.
struct GdnDecodeShape {
    unsigned hidden, key_heads, value_heads, head_dim, taps, a8_pitch;

    [[nodiscard]] constexpr bool operator==(const GdnDecodeShape&) const noexcept = default;

    [[nodiscard]] constexpr bool valid() const noexcept {
        constexpr auto limit = std::numeric_limits<unsigned>::max();
        if (!hidden || !key_heads || !value_heads || !head_dim || head_dim % 32U ||
            value_heads % key_heads || taps < 2U || !a8_pitch ||
            key_heads > limit / head_dim || value_heads > limit / head_dim)
            return false;
        const auto width = 2U * std::uint64_t{key_width()} + value_width();
        return width <= limit / taps && value_width() <= limit / head_dim &&
            value_heads <= limit / hidden && value_width() / 32U <= limit / a8_pitch;
    }

    // Extents below require a validated shape.
    [[nodiscard]] constexpr unsigned key_width() const noexcept { return key_heads * head_dim; }
    [[nodiscard]] constexpr unsigned value_width() const noexcept { return value_heads * head_dim; }
    [[nodiscard]] constexpr unsigned channels() const noexcept { return 2U * key_width() + value_width(); }
    [[nodiscard]] constexpr unsigned history_elements() const noexcept { return channels() * taps; }
    [[nodiscard]] constexpr unsigned a8_deltas() const noexcept { return value_width() / 32U * a8_pitch; }
    [[nodiscard]] constexpr unsigned matrix_elements() const noexcept { return value_width() * head_dim; }
    [[nodiscard]] constexpr std::uint64_t matrix_bytes(RecurrentStateType type) const noexcept {
        return recurrent_state_bytes(matrix_elements(), type);
    }
};

namespace shape {

// Backend policy, not a model dimension: rows of the A8 delta table (the dense A8 GEMV row capacity).
inline constexpr unsigned kA8Pitch = 256;

// The decode shape of a model descriptor's GDN block (models/*.toml -> strix/model_data). The recurrence is square per
// head, so a descriptor whose key and value head widths differ (or with a non-positive or out-of-range value) yields an
// invalid shape, which no layout is compiled for.
[[nodiscard]] constexpr GdnDecodeShape from_descriptor(std::int64_t hidden, std::int64_t key_heads, std::int64_t value_heads,
                                                       std::int64_t key_head_dim, std::int64_t value_head_dim,
                                                       std::int64_t conv_kernel, unsigned a8_pitch = kA8Pitch) noexcept {
    constexpr auto limit = static_cast<std::int64_t>(std::numeric_limits<unsigned>::max());
    const auto in_range = [](std::int64_t v) { return v > 0 && v <= limit; };
    if (key_head_dim != value_head_dim || !in_range(hidden) || !in_range(key_heads) || !in_range(value_heads) ||
        !in_range(key_head_dim) || !in_range(conv_kernel))
        return GdnDecodeShape{0, 0, 0, 0, 0, 0};
    return {static_cast<unsigned>(hidden), static_cast<unsigned>(key_heads), static_cast<unsigned>(value_heads),
            static_cast<unsigned>(key_head_dim), static_cast<unsigned>(conv_kernel), a8_pitch};
}

inline constexpr GdnDecodeShape qwen3_8_flash_next = from_descriptor(
    model_data::qwen3_8_flash_next::dims::hidden, model_data::qwen3_8_flash_next::gdn::key_heads,
    model_data::qwen3_8_flash_next::gdn::value_heads, model_data::qwen3_8_flash_next::gdn::key_head_dim,
    model_data::qwen3_8_flash_next::gdn::value_head_dim, model_data::qwen3_8_flash_next::gdn::conv_kernel);
inline constexpr GdnDecodeShape qwen4_35b_a3b = from_descriptor(
    model_data::qwen4_35b_a3b::dims::hidden, model_data::qwen4_35b_a3b::gdn::key_heads,
    model_data::qwen4_35b_a3b::gdn::value_heads, model_data::qwen4_35b_a3b::gdn::key_head_dim,
    model_data::qwen4_35b_a3b::gdn::value_head_dim, model_data::qwen4_35b_a3b::gdn::conv_kernel);

// Every shape the shared CUDA GDN kernels are compiled for. A call's runtime shape selects its entry
// (recur_decode.cu with_layout); any other shape is declined.
inline constexpr GdnDecodeShape compiled[] = {qwen3_8_flash_next, qwen4_35b_a3b};
inline constexpr unsigned compiled_count = sizeof(compiled) / sizeof(compiled[0]);

[[nodiscard]] constexpr bool is_compiled(const GdnDecodeShape& s) noexcept {
    for (const auto& c : compiled)
        if (c == s) return true;
    return false;
}

// The per-head geometry (head width, taps) every compiled shape shares; the window kernels with one fixed head layout
// (recur_parity.cu) bind it. Zero when the compiled shapes disagree.
[[nodiscard]] constexpr GdnDecodeShape compiled_heads() noexcept {
    for (const auto& c : compiled)
        if (!c.valid() || c.head_dim != compiled[0].head_dim || c.taps != compiled[0].taps) return GdnDecodeShape{0, 0, 0, 0, 0, 0};
    return compiled[0];
}

// Former names of the compiled entries (the same descriptor-generated values).
inline constexpr GdnDecodeShape gdn_2560_16x48x128 = qwen3_8_flash_next;
inline constexpr GdnDecodeShape gdn_2048_16x32x128 = qwen4_35b_a3b;

}  // namespace shape

template <GdnDecodeShape Shape>
struct GdnDecodeLayout {
    static_assert(Shape.valid());
    static constexpr unsigned hidden = Shape.hidden, key_heads = Shape.key_heads, value_heads = Shape.value_heads;
    static constexpr unsigned head_dim = Shape.head_dim, taps = Shape.taps, a8_pitch = Shape.a8_pitch;
    static constexpr unsigned key_width = Shape.key_width(), value_width = Shape.value_width();
    static constexpr unsigned channels = Shape.channels(), history_elements = Shape.history_elements();
    static constexpr unsigned a8_deltas = Shape.a8_deltas(), matrix_elements = Shape.matrix_elements();

    template <RecurrentStateType Type>
    static constexpr auto matrix_bytes = Shape.matrix_bytes(Type);
};

struct DecodeWeights {
    const float* beta;  // [value_heads][hidden]
    const float* alpha; // [value_heads][hidden]
    const float* dt;
    const float* a;     // negative exp(A_log)
    const float* conv;  // [channels][taps], oldest first
    const float* gain;  // [head_dim]
    float l2_eps = 1e-6F;
    float rms_eps = 1e-6F;
};

struct DecodeRow {
    const std::uint16_t* input;  // BF16 [hidden]
    const float* qkv;           // [Q, K, V]
    const float* z;             // [value_width], BF16-valued FP32 producer output
    float* prepared;            // [channels], 16-byte aligned; can equal qkv
    float* beta;                // [value_heads]
    float* log_decay;           // [value_heads]
    float* out;                 // [value_width]
    float* raw_capture = nullptr; // optional [channels], before BF16 conversion
};

struct DecodeState {
    std::uint16_t* history;     // BF16 [channels][taps], shifted in place
    const void* matrix_in;      // [value_heads][key][value], type below
    void* matrix_out;           // may equal matrix_in
    RecurrentStateType type = RecurrentStateType::f32;
};

struct DecodeA8 {
    std::int8_t* codes = nullptr; // [value_width]
    float* deltas = nullptr;      // [value_width / 32][a8_pitch], writes row 0
};

}  // namespace strix::ops::recur
