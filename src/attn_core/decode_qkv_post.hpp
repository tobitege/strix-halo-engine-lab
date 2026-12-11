#pragma once

#include "exec/hip_decode_small_ops.hpp"
#include "ops/rope/rope.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#define STRIX_QKV_POST_HD __host__ __device__
#else
#define STRIX_QKV_POST_HD
#endif

namespace strix::attn_core::decode_qkv_post {

// One token, with tightly packed heads in each plane. Norm operates on a
// prefix of each head (or is absent). Rotation may overlap that prefix.
struct Plane {
    float* data{};
    unsigned heads{};
    unsigned width{};
    unsigned norm_width{};
    const std::uint16_t* gain{};
    unsigned rotary_offset{};
    bool round_row{};
};

struct Args {
    Plane query;
    Plane key_value;
    unsigned rotary_pairs{};
    const float* cos{};
    const float* sin{};
    const std::uint32_t* position{};
    float epsilon{};
    std::uint16_t* cache_row{};  // Optional, one KV head encoded as BF16.
};

// The 256-lane reduction of the separate BF16 RMS rows for widths > 256.
// Smaller norms use a different launch geometry and fall back.
inline constexpr unsigned kLanes = 256U;
inline constexpr unsigned kNormRegs = 4U;
inline constexpr unsigned kMaxWidth = kLanes * kNormRegs;

constexpr bool fits(const Plane& plane, unsigned pairs) {
    return plane.data && plane.heads > 0U && plane.heads <= 65535U &&
           plane.width <= kMaxWidth && plane.width % 2U == 0U &&
           (plane.norm_width == 0U || plane.norm_width > kLanes) && plane.norm_width <= plane.width &&
           plane.rotary_offset <= plane.width && plane.rotary_offset % 2U == 0U &&
           pairs <= (plane.width - plane.rotary_offset) / 2U;
}

constexpr bool fits(const Args& args) {
    return args.rotary_pairs > 0U && args.cos && args.sin && args.position &&
           fits(args.query, args.rotary_pairs) && fits(args.key_value, args.rotary_pairs) &&
           args.query.heads <= 65535U - args.key_value.heads &&
           args.query.data != args.key_value.data && !args.key_value.round_row &&
           (!args.cache_row || args.key_value.heads == 1U);
}

enum class Leaf { query_norm, query_rope, query_round, kv_norm, kv_rope, kv_cache };

// Shared lowering of the post-projection schedule. The split backend binds
// each leaf independently. The fused backend owns one head per block.
template <class Status, class Fused, class Split>
Status submit(const Args& args, bool requested, Status success, const Fused& fused, const Split& split) {
    return exec::hip_decode::dispatch_small_ops(requested && fits(args), fused, [&] {
        using exec::hip_decode::submit_leaves;
        return submit_leaves(success,
            [&] { return args.query.norm_width ? split(Leaf::query_norm) : success; },
            [&] { return split(Leaf::query_rope); },
            [&] { return args.query.round_row ? split(Leaf::query_round) : success; },
            [&] { return args.key_value.norm_width ? split(Leaf::kv_norm) : success; },
            [&] { return split(Leaf::kv_rope); },
            [&] { return args.cache_row ? split(Leaf::kv_cache) : success; });
    });
}

// Each caller owns both columns per invocation. In addition to returning the
// final FP32 image, a KV plane can publish the matching cache bytes.
STRIX_QKV_POST_HD inline void finish_pair(const Plane& plane, unsigned pair, unsigned pairs,
                                         const float* cos, const float* sin, float* row,
                                         std::uint16_t* cache) {
    const unsigned i = 2U * pair;
    const unsigned first = plane.rotary_offset / 2U;
    const bool rotary = pair >= first && pair - first < pairs;
    if (!rotary && !plane.round_row && !cache) return;
    float a = row[i], b = row[i + 1U];
    if (rotary) {
        const unsigned p = pair - first;
        ops::rope::rotate_bf16_pair(a, b, cos[p], sin[p]);
    }
    if (plane.round_row) {
        a = weight::scalar_float::bf16_round(a);
        b = weight::scalar_float::bf16_round(b);
    }
    if (rotary || plane.round_row) {
        row[i] = a;
        row[i + 1U] = b;
    }
    if (cache) {
        cache[i] = attn::cache_rows::encode(a);
        cache[i + 1U] = attn::cache_rows::encode(b);
    }
}

}  // namespace strix::attn_core::decode_qkv_post

#undef STRIX_QKV_POST_HD
