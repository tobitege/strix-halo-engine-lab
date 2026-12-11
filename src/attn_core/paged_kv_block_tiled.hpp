#pragma once
// Block-tiled 64-token KV pages (layout and lifecycle: strix/session/paged_kv_pool.hpp): element addressing, the
// per-form store / load statements shared by host and device, the host reference of append / gather / seal, the
// pre-softmax V-load hoist trait of the sparse attention, and (HIP) the append / gather / seal kernels.
//
// Addressing of one layer image, token t = 4 pblk + tok of the page, kv head h, feature f = 16 tile + d:
//   K element  (((pblk * kv_heads + h) * (head_dim / 16) + tile) * 4 + tok) * 16 + d
//   V element  ((pblk * kv_heads + h) * head_dim + f) * 4 + tok
//   scale      (plane * kv_heads + h) * 64 + t            plane 0 = K, 1 = V (int8 form; 4-byte FP32 elements)
//   index      pblk * index_elements + e
// K keeps the 4 tokens of a compression block adjacent for each 16-feature tile (one 128-byte BF16 read is a 4 x 16
// operand tile); V keeps them adjacent per feature (one 8-byte BF16 read is the 4 values a block contributes to one
// output feature).
//
// Forms. The source of a store is the canonical BF16 row of one (token, kv head): K [head_dim] and V [head_dim] bits.
//   exact_bf16  stores the bits. Readers widen them (shift): the values and every later statement are the incumbent's.
//   fast_f16v   K as exact; V = binary16 round-to-nearest-even of the BF16 value (numeric::f16_bits), equal to the BF16
//               value whenever it is a binary16 normal, changed below 2^-14 and above 65504.
//   turbo_int8  the kv-int8-tok-v1 statements (strix/attn/kv_int8_token.hpp: magnitude, max_step, scale, code) on the
//               BF16 row, with the FP32 scale stored as its 4 bytes: codes and scale equal encode_row_ref of the row, and
//               a reader's code * scale uses that scale. Every finite row has a finite, non-zero scale (the largest BF16
//               magnitude / 127 is a normal FP32 number, the smallest is a non-zero subnormal); a row holding a NaN or
//               an infinity gets scale NaN and reports kv_int8_token::status_nonfinite.
// A bit-changing form is a FAST / TURBO lever under its identity and needs its gate; nothing here enables one.
//
// Sealed index keys are copied as bits; forming them is the indexer block pool's statement, not this file's.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "strix/attn/kv_int8_token.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/session/paged_kv_pool.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PKBT_HD __host__ __device__
#else
#define STRIX_PKBT_HD
#endif

namespace strix::attn_core::paged_kv_block_tiled {

namespace pkv = strix::session::paged_kv;
using pkv::Geometry;
using pkv::Layout;
using pkv::LayoutKind;

inline constexpr std::uint32_t kPlaneK = 0U, kPlaneV = 1U;

// ---- element addressing (token = position within the page, 0 .. 63) ------------------------------------------------
[[nodiscard]] STRIX_PKBT_HD constexpr std::uint32_t k_element(const Geometry& g, std::uint32_t token,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const std::uint32_t pblk = token / pkv::kBlockTokens, tok = token % pkv::kBlockTokens;
    const std::uint32_t tile = feature / pkv::kFeatureTile, d = feature % pkv::kFeatureTile;
    return (((pblk * g.kv_heads + kv_head) * (g.head_dim / pkv::kFeatureTile) + tile) * pkv::kBlockTokens + tok) *
               pkv::kFeatureTile + d;
}
[[nodiscard]] STRIX_PKBT_HD constexpr std::uint32_t v_element(const Geometry& g, std::uint32_t token,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const std::uint32_t pblk = token / pkv::kBlockTokens, tok = token % pkv::kBlockTokens;
    return ((pblk * g.kv_heads + kv_head) * g.head_dim + feature) * pkv::kBlockTokens + tok;
}
[[nodiscard]] STRIX_PKBT_HD constexpr std::uint32_t scale_element(const Geometry& g, std::uint32_t plane,
    std::uint32_t kv_head, std::uint32_t token) noexcept {
    return (plane * g.kv_heads + kv_head) * pkv::kPageTokens + token;
}
[[nodiscard]] STRIX_PKBT_HD constexpr std::uint32_t index_element(const Geometry& g, std::uint32_t pblk,
    std::uint32_t element) noexcept {
    return pblk * g.index_elements + element;
}

// One layer of one slot: the arena, the slot's page table and the layout.
struct LayerView {
    std::uint8_t* arena = nullptr;
    const std::uint32_t* page_table = nullptr;  // physical page of positions [64 i, 64 i + 64)
    Layout layout{};
    std::uint32_t layer = 0;

    [[nodiscard]] STRIX_PKBT_HD std::uint8_t* page(std::uint32_t position) const noexcept {
        return arena + layout.layer_page_offset(page_table[position >> pkv::kPageShift], layer);
    }
};

namespace detail {
[[nodiscard]] STRIX_PKBT_HD inline std::uint16_t load16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8U));
}
STRIX_PKBT_HD inline void store16(std::uint8_t* p, std::uint16_t bits) noexcept {
    p[0] = static_cast<std::uint8_t>(bits & 0xffU);
    p[1] = static_cast<std::uint8_t>(bits >> 8U);
}
[[nodiscard]] STRIX_PKBT_HD inline std::uint32_t load32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}
STRIX_PKBT_HD inline void store32(std::uint8_t* p, std::uint32_t bits) noexcept {
    p[0] = static_cast<std::uint8_t>(bits & 0xffU);
    p[1] = static_cast<std::uint8_t>((bits >> 8U) & 0xffU);
    p[2] = static_cast<std::uint8_t>((bits >> 16U) & 0xffU);
    p[3] = static_cast<std::uint8_t>(bits >> 24U);
}
// FP32 scale of (plane, kv head, token) of the int8 form, as stored.
[[nodiscard]] STRIX_PKBT_HD inline float load_scale(const std::uint8_t* layer_page, const Layout& l, std::uint32_t plane,
    std::uint32_t kv_head, std::uint32_t token) noexcept {
    return __builtin_bit_cast(float,
        load32(layer_page + l.scale_offset + pkv::kScaleBytes * scale_element(l.geometry, plane, kv_head, token)));
}
[[nodiscard]] STRIX_PKBT_HD inline float widen(std::uint16_t bf16) noexcept {
    return numeric::bf16_bits::bf16_to_float(bf16);
}
}  // namespace detail

// ---- store: one (token, kv head) row from canonical BF16 bits; returns a status word (0 or status_nonfinite) --------
template <LayoutKind Kind>
STRIX_PKBT_HD inline unsigned store_head_row(std::uint8_t* layer_page, const Layout& l, std::uint32_t token,
    std::uint32_t kv_head, const std::uint16_t* k, const std::uint16_t* v) noexcept {
    namespace q8 = attn::kv_int8_token;
    const Geometry& g = l.geometry;
    std::uint8_t* kp = layer_page + l.k_offset;
    std::uint8_t* vp = layer_page + l.v_offset;
    if constexpr (Kind == LayoutKind::turbo_int8) {
        unsigned status = 0U;
        for (std::uint32_t plane = 0; plane < 2U; ++plane) {
            const std::uint16_t* source = plane == kPlaneK ? k : v;
            float amax = 0.0F;
            for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                const float x = detail::widen(source[f]);
                amax = q8::max_step(amax, q8::magnitude(x, x));
            }
            const float s = q8::scale(amax);
            detail::store32(layer_page + l.scale_offset + pkv::kScaleBytes * scale_element(g, plane, kv_head, token),
                __builtin_bit_cast(std::uint32_t, s));
            for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                const auto code = static_cast<std::int8_t>(q8::code(detail::widen(source[f]), s));
                if (plane == kPlaneK) kp[k_element(g, token, kv_head, f)] = static_cast<std::uint8_t>(code);
                else vp[v_element(g, token, kv_head, f)] = static_cast<std::uint8_t>(code);
            }
            if (!q8::finite(s)) status |= q8::status_nonfinite;
        }
        return status;
    } else {
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            detail::store16(kp + 2U * k_element(g, token, kv_head, f), k[f]);
            const std::uint16_t value = Kind == LayoutKind::fast_f16v
                ? numeric::f16_bits::f32_to_f16_bits(detail::widen(v[f])) : v[f];
            detail::store16(vp + 2U * v_element(g, token, kv_head, f), value);
        }
        return 0U;
    }
}

// ---- load: the FP32 value a reader of the form sees -------------------------------------------------------------------
template <LayoutKind Kind>
[[nodiscard]] STRIX_PKBT_HD inline float load_k(const std::uint8_t* layer_page, const Layout& l, std::uint32_t token,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const Geometry& g = l.geometry;
    const std::uint8_t* kp = layer_page + l.k_offset;
    if constexpr (Kind == LayoutKind::turbo_int8) {
        const float s = detail::load_scale(layer_page, l, kPlaneK, kv_head, token);
        return attn::kv_int8_token::decode(static_cast<std::int8_t>(kp[k_element(g, token, kv_head, feature)]), s);
    } else {
        return detail::widen(detail::load16(kp + 2U * k_element(g, token, kv_head, feature)));
    }
}
template <LayoutKind Kind>
[[nodiscard]] STRIX_PKBT_HD inline float load_v(const std::uint8_t* layer_page, const Layout& l, std::uint32_t token,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const Geometry& g = l.geometry;
    const std::uint8_t* vp = layer_page + l.v_offset;
    if constexpr (Kind == LayoutKind::turbo_int8) {
        const float s = detail::load_scale(layer_page, l, kPlaneV, kv_head, token);
        return attn::kv_int8_token::decode(static_cast<std::int8_t>(vp[v_element(g, token, kv_head, feature)]), s);
    } else if constexpr (Kind == LayoutKind::fast_f16v) {
        return numeric::f16_bits::f16_bits_to_f32(detail::load16(vp + 2U * v_element(g, token, kv_head, feature)));
    } else {
        return detail::widen(detail::load16(vp + 2U * v_element(g, token, kv_head, feature)));
    }
}

// ---- pooled index trailer -------------------------------------------------------------------------------------------
// Key of global 4-token block `block` of the slot: BF16 bits [index_elements].
STRIX_PKBT_HD inline void store_index_key(const LayerView& view, std::uint32_t block, const std::uint16_t* key) noexcept {
    const Layout& l = view.layout;
    std::uint8_t* trailer = view.page(block * pkv::kBlockTokens) + l.index_offset;
    const std::uint32_t pblk = block % pkv::kPageBlocks;
    for (std::uint32_t e = 0; e < l.geometry.index_elements; ++e)
        detail::store16(trailer + 2U * index_element(l.geometry, pblk, e), key[e]);
}
[[nodiscard]] STRIX_PKBT_HD inline std::uint16_t load_index_bits(const LayerView& view, std::uint32_t block,
    std::uint32_t element) noexcept {
    const Layout& l = view.layout;
    return detail::load16(view.page(block * pkv::kBlockTokens) + l.index_offset +
                          2U * index_element(l.geometry, block % pkv::kPageBlocks, element));
}

// ---- host reference (also the oracle of the device kernels below) ----------------------------------------------------
// Rows are positions [first, first + rows); k and v are [rows][kv_heads][head_dim] canonical BF16 bits.
template <LayoutKind Kind>
inline unsigned append_rows_reference(const LayerView& view, std::uint32_t first, std::uint32_t rows,
    const std::uint16_t* k, const std::uint16_t* v) noexcept {
    const Geometry& g = view.layout.geometry;
    unsigned status = 0U;
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t h = 0; h < g.kv_heads; ++h) {
            const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim;
            status |= store_head_row<Kind>(view.page(first + r), view.layout, (first + r) % pkv::kPageTokens, h,
                k + at, v + at);
        }
    return status;
}
// Reader values of positions [first, first + rows): k and v are [rows][kv_heads][head_dim] FP32.
template <LayoutKind Kind>
inline void gather_rows_reference(const LayerView& view, std::uint32_t first, std::uint32_t rows, float* k,
    float* v) noexcept {
    const Geometry& g = view.layout.geometry;
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t h = 0; h < g.kv_heads; ++h)
            for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim + f;
                const std::uint8_t* page = view.page(first + r);
                k[at] = load_k<Kind>(page, view.layout, (first + r) % pkv::kPageTokens, h, f);
                v[at] = load_v<Kind>(page, view.layout, (first + r) % pkv::kPageTokens, h, f);
            }
}
// keys [blocks.count()][index_elements] BF16 bits of blocks [blocks.first, blocks.end).
inline void seal_index_reference(const LayerView& view, pkv::BlockRange blocks, const std::uint16_t* keys) noexcept {
    for (std::uint32_t b = blocks.first; b < blocks.end; ++b)
        store_index_key(view, b, keys + std::size_t{b - blocks.first} * view.layout.geometry.index_elements);
}

// ---- pre-softmax V-load hoist -----------------------------------------------------------------------------------------
// The sparse attention of a query attends the 4 tokens of each selected block. Its output feature f of kv head h is
//   out = sum over the selected blocks in key order, tokens 0 .. 3 ascending, of p[block][tok] * v[block][tok][f]
// with each product and each sum a separate FP32 operation. In the transposed V plane the four v of one (block, h, f)
// are one adjacent group, so a reader can issue that load while the scores of the block are still being formed (before
// the softmax normalisation exists) and keep the group staged; the weighted sum afterwards reads no memory. The hoist
// moves loads only: the values, the products and the order of the sums are the statements above, so the output bits
// are those of the reader that loads after the softmax.
//
// Partial blocks. The last block of a slot may hold 1 .. 3 live tokens; the bytes of its other tokens are stale (reader
// rule of strix/session/paged_kv_pool.hpp). load and accumulate therefore take the live token count of the block
// (block_tokens): tokens at or past it are neither loaded nor added, exactly as the incumbent reader that stops at the
// last position. A zero weight is not a substitute (0 x a stale Inf is NaN).
template <LayoutKind Kind>
struct VLoadHoist {
    struct Group {
        float v[pkv::kBlockTokens];
    };
    // Bytes of one adjacent group in the page (one 8-byte read for the 16-bit forms, 4 bytes for int8).
    [[nodiscard]] STRIX_PKBT_HD static constexpr std::uint32_t group_bytes(const Layout& l) noexcept {
        return pkv::kBlockTokens * l.v_element_bytes;
    }
    // Byte offset of the group of (pblk, kv head, feature) in the layer image.
    [[nodiscard]] STRIX_PKBT_HD static constexpr std::uint32_t group_offset(const Layout& l, std::uint32_t pblk,
        std::uint32_t kv_head, std::uint32_t feature) noexcept {
        return l.v_offset + l.v_element_bytes * v_element(l.geometry, pblk * pkv::kBlockTokens, kv_head, feature);
    }
    // Staged FP32 bytes of `blocks` selected blocks of one kv head (the caller's register / LDS budget).
    [[nodiscard]] STRIX_PKBT_HD static constexpr std::uint64_t staging_bytes(const Layout& l,
        std::uint32_t blocks) noexcept {
        return std::uint64_t{blocks} * l.geometry.head_dim * pkv::kBlockTokens * sizeof(float);
    }
    [[nodiscard]] STRIX_PKBT_HD static constexpr bool admitted(const Layout& l, std::uint32_t blocks,
        std::uint64_t staging_capacity_bytes) noexcept {
        return staging_bytes(l, blocks) <= staging_capacity_bytes;
    }
    // Live tokens of global block `block` of a slot holding `length` positions: 4, or 1 .. 3 for the tail block (0: none).
    [[nodiscard]] STRIX_PKBT_HD static constexpr std::uint32_t block_tokens(std::uint32_t length,
        std::uint32_t block) noexcept {
        const std::uint64_t first = std::uint64_t{block} * pkv::kBlockTokens;
        if (first >= length) return 0U;
        const std::uint64_t live = length - first;
        return live < pkv::kBlockTokens ? static_cast<std::uint32_t>(live) : pkv::kBlockTokens;
    }
    // The hoisted load: the reader values of the first `tokens` (<= 4) tokens of block pblk of the page. The other
    // entries of the group are +0.0 and are never read by accumulate with the same count.
    [[nodiscard]] STRIX_PKBT_HD static Group load(const std::uint8_t* layer_page, const Layout& l, std::uint32_t pblk,
        std::uint32_t kv_head, std::uint32_t feature, std::uint32_t tokens) noexcept {
        Group group{};
        for (std::uint32_t tok = 0; tok < tokens && tok < pkv::kBlockTokens; ++tok)
            group.v[tok] = load_v<Kind>(layer_page, l, pblk * pkv::kBlockTokens + tok, kv_head, feature);
        return group;
    }
    // acc + p[0] v[0] + ... + p[tokens - 1] v[tokens - 1], left to right, no contraction.
    [[nodiscard]] STRIX_PKBT_HD static float accumulate(float acc, const float* p, const Group& group,
        std::uint32_t tokens) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        for (std::uint32_t tok = 0; tok < tokens && tok < pkv::kBlockTokens; ++tok) {
            const float product = p[tok] * group.v[tok];
            acc = acc + product;
        }
        return acc;
    }
};

#if defined(__HIPCC__)
// ---- HIP kernels ------------------------------------------------------------------------------------------------------
// Sources and destinations are device memory; the page table covers every addressed position (the pool mapped the
// pages before the launch). Rows of one launch belong to one slot and one layer. Each (row, kv head) is one thread:
// the row statements are store_head_row / load_k / load_v above, so the bytes are the host reference's.
struct AppendArgs {
    LayerView view;
    const std::uint16_t* k = nullptr;  // [rows][kv_heads][head_dim] canonical BF16 bits
    const std::uint16_t* v = nullptr;
    unsigned* status = nullptr;        // optional: OR of the row status words
    std::uint32_t first = 0, rows = 0;
};
struct GatherArgs {
    LayerView view;
    float* k = nullptr;  // [rows][kv_heads][head_dim] reader values
    float* v = nullptr;
    std::uint32_t first = 0, rows = 0;
};
struct SealArgs {
    LayerView view;
    const std::uint16_t* keys = nullptr;  // [blocks][index_elements] BF16 bits
    std::uint32_t first_block = 0, blocks = 0;
};

inline constexpr unsigned kRowThreads = 64U, kSealThreads = 128U;

template <LayoutKind Kind>
__global__ __launch_bounds__(kRowThreads) void append_kernel(AppendArgs a) {
    const Geometry& g = a.view.layout.geometry;
    const std::uint32_t item = blockIdx.x * kRowThreads + threadIdx.x;
    if (item >= a.rows * g.kv_heads) return;
    const std::uint32_t row = item / g.kv_heads, head = item % g.kv_heads, position = a.first + row;
    const std::size_t at = std::size_t{item} * g.head_dim;
    const unsigned status = store_head_row<Kind>(a.view.page(position), a.view.layout, position % pkv::kPageTokens,
        head, a.k + at, a.v + at);
    if (status != 0U && a.status != nullptr) atomicOr(a.status, status);
}

template <LayoutKind Kind>
__global__ __launch_bounds__(kRowThreads) void gather_kernel(GatherArgs a) {
    const Geometry& g = a.view.layout.geometry;
    const std::uint32_t item = blockIdx.x * kRowThreads + threadIdx.x;
    if (item >= a.rows * g.kv_heads) return;
    const std::uint32_t row = item / g.kv_heads, head = item % g.kv_heads, position = a.first + row;
    const std::uint8_t* page = a.view.page(position);
    const std::size_t at = std::size_t{item} * g.head_dim;
    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
        a.k[at + f] = load_k<Kind>(page, a.view.layout, position % pkv::kPageTokens, head, f);
        a.v[at + f] = load_v<Kind>(page, a.view.layout, position % pkv::kPageTokens, head, f);
    }
}

// grid (blocks): one work-group copies one sealed key into its trailer entry.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void seal_index_kernel(SealArgs a) {
    const Layout& l = a.view.layout;
    const std::uint32_t block = a.first_block + blockIdx.x;
    std::uint8_t* trailer = a.view.page(block * pkv::kBlockTokens) + l.index_offset;
    const std::uint16_t* key = a.keys + std::size_t{blockIdx.x} * l.geometry.index_elements;
    for (std::uint32_t e = threadIdx.x; e < l.geometry.index_elements; e += Threads)
        detail::store16(trailer + 2U * index_element(l.geometry, block % pkv::kPageBlocks, e), key[e]);
}

template <LayoutKind Kind>
inline hipError_t enqueue_append(const AppendArgs& a, hipStream_t stream) {
    const std::uint32_t items = a.rows * a.view.layout.geometry.kv_heads;
    if (items == 0U) return hipSuccess;
    if (a.view.layout.kind != Kind) return hipErrorInvalidValue;
    append_kernel<Kind><<<(items + kRowThreads - 1U) / kRowThreads, kRowThreads, 0, stream>>>(a);
    return hipGetLastError();
}
template <LayoutKind Kind>
inline hipError_t enqueue_gather(const GatherArgs& a, hipStream_t stream) {
    const std::uint32_t items = a.rows * a.view.layout.geometry.kv_heads;
    if (items == 0U) return hipSuccess;
    if (a.view.layout.kind != Kind) return hipErrorInvalidValue;
    gather_kernel<Kind><<<(items + kRowThreads - 1U) / kRowThreads, kRowThreads, 0, stream>>>(a);
    return hipGetLastError();
}
inline hipError_t enqueue_seal_index(const SealArgs& a, hipStream_t stream) {
    if (a.blocks == 0U) return hipSuccess;
    seal_index_kernel<kSealThreads><<<a.blocks, kSealThreads, 0, stream>>>(a);
    return hipGetLastError();
}
#endif  // __HIPCC__

}  // namespace strix::attn_core::paged_kv_block_tiled

#undef STRIX_PKBT_HD
