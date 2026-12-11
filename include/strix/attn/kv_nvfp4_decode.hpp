#pragma once
// Shared contract of the NVFP4 K/V shadow read by dense decode / verify attention (backend-neutral data and arithmetic;
// CUDA split providers in src/cuda/core/attn_flash8.cu, shadow contract strix/attn/cache_shadow.hpp Form::fp4 for the HIP
// layout of the same values).
//
// Storage: the shared row-sidecar form strix/kv_storage.hpp Form::nvfp4_g16_row (kv-nvfp4-g16-row-pow2-v1), written by the
// shared row codec (strix/session/kv_row_codec.hpp) from a BF16 master: per (kv head, position) row of head_dim features
// E2M1 codes (two per byte, even feature in the low nibble), one E4M3 power-of-two multiplier per 16 features and one outer
// FP32 power of two per row. K and V are two planes of kv::plane_layout(form, {kv_heads, head_dim}, max_positions)
// ([head][physical row] arrays; physical row = position). Value = E2M1 * E4M3 multiplier * outer, exact in FP32.
// The BF16 cache stays the master: a tile that holds a sink key or one of the row's recent keys is read from it.
//
// Read policy (FAST class, tile granular, depends only on the row's position, never on the row count or the launch):
//   the keys of a row are split in absolute tiles of `tile` positions; tile t covers [t * tile, min((t + 1) * tile, last + 1))
//   where last is the row's position. A tile that holds a key below `bf16_head` or one of the row's last `bf16_tail` keys
//   reads the BF16 cache, every other tile reads the shadow (the HIP Args::bf16_head / bf16_tail policy, same defaults).
//
// Int4G16 trait (--kv int4, TURBO class; values of strix/attn/cache_shadow.hpp Form::i4, kv-shadow-i4g16-v1): the same read
// policy and reader body with another code decode. Per (kv head, position) row: head_dim / 2 code bytes (signed nibbles,
// even feature low) at row * head_dim / 2, then one half scale per 16 features at scale_offset + row * head_dim / 8 bytes
// (int4_layout). Value = widen(nibble) * half(scale), encoded by cache_shadow::encode_group4 from the BF16 row.
#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/kv_nvfp4_rne.hpp"
#include "strix/kv_storage.hpp"
#include "strix/session/kv_row_codec.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_KVN_HD __host__ __device__ inline
#else
#define STRIX_KVN_HD inline
#endif

namespace strix::attn::kv_nvfp4 {
namespace sf = ::strix::weight::scalar_float;

inline constexpr ::strix::kv::Form form = ::strix::kv::Form::nvfp4_g16_row;
inline constexpr unsigned tile = 256U;       // keys per split block (absolute positions)
inline constexpr unsigned bf16_head = 256U;  // tiles holding a key below this read BF16 (sink rows)
inline constexpr unsigned bf16_tail = 256U;  // tiles holding one of the row's last keys read BF16 (recent rows)
inline constexpr unsigned group = 16U;       // features per E4M3 multiplier

// Whether the tile starting at `begin` of a row whose last key is `last` is read from the BF16 cache.
STRIX_KVN_HD bool tile_from_bf16(std::uint64_t begin, std::uint64_t last) {
    const std::uint64_t end = last + 1U - begin < tile ? last + 1U : begin + tile;
    return begin < bf16_head || (bf16_tail != 0U && begin <= last && end + bf16_tail > last + 1U);
}

// Positions of the row [0, last] read from the shadow: the tiles that are not BF16.
STRIX_KVN_HD std::uint64_t shadow_keys(std::uint64_t last) {
    std::uint64_t keys = 0;
    for (std::uint64_t begin = 0; begin <= last; begin += tile)
        if (!tile_from_bf16(begin, last)) keys += last + 1U - begin < tile ? last + 1U - begin : tile;
    return keys;
}

// Multiplier of one 16-feature group: E4M3 multiplier code times the row's outer power of two (exact).
STRIX_KVN_HD float group_multiplier(std::uint8_t multiplier_code, float outer) { return sf::e4m3(multiplier_code) * outer; }
// One feature: nibble of the packed code byte pair (feature f sits in bits 4 * (f & 1) of byte f / 2).
STRIX_KVN_HD float value(unsigned nibble, float multiplier) { return sf::e2m1(static_cast<std::uint8_t>(nibble & 15U)) * multiplier; }

// Int4G16 plane of `kv_heads` x `max_positions` rows: codes [head][position][head_dim / 2], then half scales
// [head][position][head_dim / 16]. The fields row.codes / row.scales / scale_offset / bytes are set (form, outer unused).
inline ::strix::kv::PlaneLayout int4_layout(unsigned kv_heads, unsigned head_dim, std::uint32_t max_positions) {
    ::strix::kv::PlaneLayout l{};
    if (kv_heads == 0U || head_dim == 0U || head_dim % group != 0U || max_positions == 0U) return l;
    const std::uint64_t rows = std::uint64_t(kv_heads) * max_positions;
    l.shape = {kv_heads, head_dim};
    l.rows = max_positions;
    l.row = {head_dim / 2U, head_dim / group * 2U, 0U};
    l.scale_offset = rows * l.row.codes;
    l.bytes = rows * l.row.payload();
    return l;
}
// One Int4G16 feature: signed nibble times the group's half scale (decoded once per group by the caller).
STRIX_KVN_HD float int4_value(unsigned nibble, float scale) {
    namespace cs = ::strix::attn::cache_shadow;
    return cs::Int4G16::decode(cs::Int4G16::widen(nibble), scale);
}

// Byte accounting (host only: kv_storage sizes are host constexpr).
// Bytes one decode row reads from K and V of one kv head's `keys` shadow keys / BF16 keys (scales included).
inline std::uint64_t shadow_row_bytes(unsigned head_dim, bool int4 = false) {
    if (int4) return 2ULL * (head_dim / 2U + head_dim / group * 2U);
    const auto row = ::strix::kv::head_row_bytes(form, head_dim);
    return 2U * row.payload();
}
STRIX_KVN_HD std::uint64_t bf16_row_bytes(unsigned head_dim) { return 2ULL * head_dim * 2U; }

// Bytes one decode step reads from `layers` attention layers at last key `last`: shadow tiles at the shadow row size, the
// others at BF16.
inline std::uint64_t read_bytes(std::uint64_t last, unsigned kv_heads, unsigned head_dim, unsigned layers, bool int4 = false) {
    const std::uint64_t keys = last + 1U, shadow = shadow_keys(last);
    return (shadow * shadow_row_bytes(head_dim, int4) + (keys - shadow) * bf16_row_bytes(head_dim)) * kv_heads * layers;
}

}  // namespace strix::attn::kv_nvfp4
#undef STRIX_KVN_HD
