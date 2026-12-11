#pragma once
// Shared low-precision KV row forms over any attention cache row (host reference; the device writers / readers of every
// engine implement these statements and are checked against them).
//
// One codec for every engine: the group / head codecs of strix/attn/cache_shadow.hpp (Int8G16 kv-shadow-i8g16-v1,
// Int4G16 kv-shadow-i4g16-v1, K8V4 kv-shadow-k8v4g16-v1, NVFP4 kv-nvfp4-g16-row-pow2-v1 and its E4M3-RNE variant) applied
// to the row an engine stores per position and layer. An engine binds a Geometry (data only), never its own codec:
//
//   Store::heads    separate K and V planes, width = kv_heads * head_dim (GQA / MHA caches: Qwen, Inkling, MiniMax,
//                   Nemotron / Gemma global layers). NVFP4 takes its outer exponent per head (head_dim features).
//   Store::latent   one row read as key AND value (MLA latent [kv_lora | rope tail], cache_rows.hpp; GLM, Hy4, ERNIE MLA
//                   layers; ERNIE / DS41-style compressed rows stored in BF16). The rope tail (bf16_tail features) stays
//                   BF16: it is small (64 of 576) and carries the position phase. K8V4 has no separate value plane here:
//                   the latent is a key, so K8V4 resolves to Int8G16 (resolved_form()).
//
// Quantised span: features [0, width - bf16_tail), a multiple of 16 (and of head_dim for heads NVFP4). The decoded value
// of every feature obeys bound(): |x - decode(encode(x))| <= bound(form, group amax) with
//   Int8G16  amax / 254 * (1 + 2^-9)   (half scale amax / 127, round to nearest, clamp +-127)
//   Int4G16  amax / 14  * (1 + 2^-9)   (half scale amax / 7, clamp +-7)
//   NVFP4    amax / 3                  (E2M1 points spaced <= 2 units, unit <= amax / 3 for both scale rules)
// A BF16 feature (tail, or Form::none) is copied bit for bit: the EXACT path (BF16 master, no form) is the identity.
#include "strix/attn/cache_shadow.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strix::attn::kv_row_forms {
namespace cs = strix::attn::cache_shadow;
using cs::Form;

enum class Store : std::uint8_t { heads = 0, latent = 1 };

struct Geometry {
    Store store = Store::heads;
    std::uint32_t width = 0;      // features per row (one plane)
    std::uint32_t head_dim = 0;   // NVFP4 outer-exponent span (heads); latent: the quantised span
    std::uint32_t bf16_tail = 0;  // trailing BF16 features (latent rope tail)
    [[nodiscard]] constexpr std::uint32_t span() const noexcept { return width - bf16_tail; }
    [[nodiscard]] constexpr std::uint32_t planes() const noexcept { return store == Store::heads ? 2U : 1U; }
    [[nodiscard]] constexpr bool valid() const noexcept {
        if (width == 0U || bf16_tail >= width || span() % cs::group != 0U) return false;
        if (store == Store::heads) return bf16_tail == 0U && head_dim != 0U && width % head_dim == 0U && head_dim % cs::group == 0U;
        return true;
    }
};

// The form a plane of this store is written in (K8V4 on a K = V latent is the key form).
[[nodiscard]] constexpr Form resolved_form(Form f, Store s) noexcept {
    return s == Store::latent && f == Form::k8v4 ? Form::kv8 : f;
}
[[nodiscard]] constexpr Form plane_form(Form f, Store s, bool value) noexcept {
    return cs::plane_form(resolved_form(f, s), value);
}
[[nodiscard]] constexpr bool lossy(Form f) noexcept {
    return f == Form::kv8 || f == Form::i4 || f == Form::k8v4 || cs::fp4(f);
}

// Bytes of one plane row: codes + scale words of the quantised span + BF16 tail.
[[nodiscard]] constexpr std::uint64_t plane_bytes(Form f, const Geometry& g) noexcept {
    if (!lossy(f)) return 2ULL * g.width;
    return cs::code_bytes(f, g.span()) + 2ULL * (g.span() / cs::group) + 2ULL * g.bf16_tail;
}
// Bytes per position (all planes) of a store in form f.
[[nodiscard]] constexpr std::uint64_t position_bytes(Form f, const Geometry& g) noexcept {
    if (g.store == Store::latent) return plane_bytes(resolved_form(f, g.store), g);
    return plane_bytes(plane_form(f, g.store, false), g) + plane_bytes(plane_form(f, g.store, true), g);
}

[[nodiscard]] constexpr double bound(Form f, double amax) noexcept {
    switch (f) {
        case Form::kv8: return amax / 254.0 * (1.0 + 1.0 / 512.0);
        case Form::i4: return amax / 14.0 * (1.0 + 1.0 / 512.0);
        case Form::fp4:
        case Form::fp4_rne: return amax / 3.0;
        default: return 0.0;
    }
}

// One encoded plane row: caller-owned buffers of plane_bytes() split as codes | scales | tail.
struct PlaneRow {
    std::uint8_t* codes = nullptr;    // code_bytes(form, span)
    std::uint16_t* scales = nullptr;  // span / 16 words (half for Int8G16 / Int4G16, BF16 exponent for NVFP4)
    std::uint16_t* tail = nullptr;    // bf16_tail BF16 words
};

// Encode one BF16 plane row (`plane_form` already resolved). Returns cache_shadow flags (flag_nonfinite).
inline unsigned encode_plane(Form form, const Geometry& g, const std::uint16_t* row, PlaneRow out) {
    unsigned failure = 0U;
    const std::uint32_t span = g.span();
    if (cs::fp4(form)) {
        const std::uint32_t head = g.store == Store::heads ? g.head_dim : span;
        for (std::uint32_t h = 0; h < span / head; ++h) {
            failure |= form == Form::fp4 ? cs::encode_fp4_head<Form::fp4>(row + h * head, head, out.codes + h * head / 2U, out.scales + h * head / cs::group)
                                         : cs::encode_fp4_head<Form::fp4_rne>(row + h * head, head, out.codes + h * head / 2U, out.scales + h * head / cs::group);
        }
    } else {
        for (std::uint32_t grp = 0; grp < span / cs::group; ++grp) {
            float x[cs::group];
            for (unsigned j = 0; j < cs::group; ++j) x[j] = cs::bf16_value(row[grp * cs::group + j]);
            if (form == Form::kv8)
                failure |= cs::encode_group(x, reinterpret_cast<std::int8_t*>(out.codes) + grp * cs::group, out.scales[grp]);
            else
                failure |= cs::encode_group4(x, out.codes + grp * cs::group / 2U, out.scales[grp]);
        }
    }
    if (g.bf16_tail != 0U) std::memcpy(out.tail, row + span, 2U * g.bf16_tail);
    return failure;
}

// Decoded value of feature i of an encoded plane row (the read every backend reproduces).
[[nodiscard]] inline float plane_value(Form form, const Geometry& g, const PlaneRow& in, std::uint32_t i) {
    if (i >= g.span()) return cs::bf16_value(in.tail[i - g.span()]);
    switch (form) {
        case Form::kv8:
            return cs::Int8G16::decode(int(std::int8_t(in.codes[i])), cs::Int8G16::scale_value(in.scales[i / cs::group]));
        case Form::i4: return cs::q4_value<Form::i4>(in.codes, in.scales, i);
        case Form::fp4: return cs::q4_value<Form::fp4>(in.codes, in.scales, i);
        case Form::fp4_rne: return cs::q4_value<Form::fp4_rne>(in.codes, in.scales, i);
        default: return 0.0F;
    }
}

}  // namespace strix::attn::kv_row_forms
