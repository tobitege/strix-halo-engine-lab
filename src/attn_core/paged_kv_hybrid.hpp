#pragma once
// Hybrid sink + recent BF16 / int8-middle slots of the block-tiled paged KV (policy and lifecycle:
// strix/session/paged_kv_hybrid_pool.hpp, identity kv-int8-hybrid-s<sink>-r<recent>-v1): the per-page dispatch of the
// existing form statements (attn_core/paged_kv_block_tiled.hpp), the two page conversions, the host reference and (HIP)
// the kernels. No new arithmetic: a BF16 page is read and written by the exact_bf16 statements, a middle page by the
// turbo_int8 statements, and the element addressing of both is that header's.
//
// Append. Rows are stored in BF16 only (store_head_row<exact_bf16> through the BF16 arena): the pool never hands an
// int8 page to a new row. An append that would touch a middle page is refused.
//
// Demotion of a page (BF16 arena -> int8 arena), per (token, kv head) and plane: the kv-int8-tok-v1 row statements
// (strix/attn/kv_int8_token.hpp: magnitude, max_step, scale, code) on the stored BF16 bits, features ascending. The
// stored bits are the canonical row, so the int8 page equals, byte for byte in its K, V and scale regions, the page
// store_head_row<turbo_int8> writes from that row. The index trailer is copied as bytes.
//
// Promotion of a partial tail page (int8 arena -> BF16 arena; only after a rewind below the committed length), per live
// token: BF16 bits = round to nearest even (numeric::bf16_bits::float_to_bf16) of the int8 reader value code x scale.
// Tokens at or past the live count are not read and not written (reader rule of the pool). The trailer is copied.
//
// Readers dispatch per page on two integers of the slot (pkv::page_kind): gather and the V-load hoist below.
#include "attn_core/paged_kv_block_tiled.hpp"
#include "strix/session/paged_kv_hybrid_pool.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PKHY_HD __host__ __device__
#else
#define STRIX_PKHY_HD
#endif

namespace strix::attn_core::paged_kv_block_tiled {

// Host reference status of an append that addresses a middle (int8) page: nothing is stored.
inline constexpr unsigned kStatusPageKind = 0x40000000U;

// One layer of one hybrid slot: both arenas, the slot's page table and its two frontier integers.
struct HybridLayerView {
    std::uint8_t* bf16_arena = nullptr;
    std::uint8_t* int8_arena = nullptr;
    const std::uint32_t* page_table = nullptr;  // physical page of positions [64 i, 64 i + 64), in the arena of its kind
    Layout bf16{};
    Layout int8{};
    std::uint32_t layer = 0;
    std::uint32_t sink_pages = 0;
    std::uint32_t demoted_end = 0;  // pool.demoted_end(slot) of the page table above (same table epoch)

    [[nodiscard]] STRIX_PKHY_HD bool is_int8(std::uint32_t position) const noexcept {
        return pkv::page_kind(sink_pages, demoted_end, position >> pkv::kPageShift) == LayoutKind::turbo_int8;
    }
    [[nodiscard]] STRIX_PKHY_HD std::uint8_t* bf16_page(std::uint32_t position) const noexcept {
        return bf16_arena + bf16.layer_page_offset(page_table[position >> pkv::kPageShift], layer);
    }
    [[nodiscard]] STRIX_PKHY_HD std::uint8_t* int8_page(std::uint32_t position) const noexcept {
        return int8_arena + int8.layer_page_offset(page_table[position >> pkv::kPageShift], layer);
    }
    // The BF16 arena as a plain exact_bf16 view (valid for positions of BF16 pages only): the append target.
    [[nodiscard]] STRIX_PKHY_HD LayerView bf16_view() const noexcept { return {bf16_arena, page_table, bf16, layer}; }
    // True when no position of [first, first + rows) is in a middle page.
    [[nodiscard]] STRIX_PKHY_HD bool appendable(std::uint32_t first, std::uint32_t rows) const noexcept {
        if (rows == 0U || demoted_end <= sink_pages) return true;
        const std::uint64_t last = (std::uint64_t{first} + rows - 1U) >> pkv::kPageShift;
        return last < sink_pages || (first >> pkv::kPageShift) >= demoted_end;
    }
};

[[nodiscard]] inline HybridLayerView make_hybrid_view(std::uint8_t* bf16_arena, std::uint8_t* int8_arena,
    const std::uint32_t* page_table, const pkv::HybridLayout& layout, std::uint32_t layer,
    std::uint32_t demoted_end) noexcept {
    return {bf16_arena, int8_arena, page_table, layout.bf16, layout.int8, layer, layout.policy.sink_pages, demoted_end};
}

// ---- load: the FP32 value a reader of the slot sees ------------------------------------------------------------------
[[nodiscard]] STRIX_PKHY_HD inline float load_k(const HybridLayerView& view, std::uint32_t position,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const std::uint32_t token = position % pkv::kPageTokens;
    return view.is_int8(position)
        ? load_k<LayoutKind::turbo_int8>(view.int8_page(position), view.int8, token, kv_head, feature)
        : load_k<LayoutKind::exact_bf16>(view.bf16_page(position), view.bf16, token, kv_head, feature);
}
[[nodiscard]] STRIX_PKHY_HD inline float load_v(const HybridLayerView& view, std::uint32_t position,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const std::uint32_t token = position % pkv::kPageTokens;
    return view.is_int8(position)
        ? load_v<LayoutKind::turbo_int8>(view.int8_page(position), view.int8, token, kv_head, feature)
        : load_v<LayoutKind::exact_bf16>(view.bf16_page(position), view.bf16, token, kv_head, feature);
}

// ---- pooled index trailer (BF16 in both page kinds; only its offset in the layer image differs) -------------------------
[[nodiscard]] STRIX_PKHY_HD inline std::uint8_t* index_trailer(const HybridLayerView& view, std::uint32_t block) noexcept {
    const std::uint32_t position = block * pkv::kBlockTokens;
    return view.is_int8(position) ? view.int8_page(position) + view.int8.index_offset
                                  : view.bf16_page(position) + view.bf16.index_offset;
}
STRIX_PKHY_HD inline void store_index_key(const HybridLayerView& view, std::uint32_t block,
    const std::uint16_t* key) noexcept {
    const Geometry& g = view.bf16.geometry;
    std::uint8_t* trailer = index_trailer(view, block);
    for (std::uint32_t e = 0; e < g.index_elements; ++e)
        detail::store16(trailer + 2U * index_element(g, block % pkv::kPageBlocks, e), key[e]);
}
[[nodiscard]] STRIX_PKHY_HD inline std::uint16_t load_index_bits(const HybridLayerView& view, std::uint32_t block,
    std::uint32_t element) noexcept {
    return detail::load16(index_trailer(view, block) +
                          2U * index_element(view.bf16.geometry, block % pkv::kPageBlocks, element));
}

// ---- page conversions ---------------------------------------------------------------------------------------------------
// Layer image `layer` of one page changing kind: source and destination layer images and their layouts.
struct PageMoveView {
    const std::uint8_t* source_arena = nullptr;
    std::uint8_t* destination_arena = nullptr;
    Layout source{};
    Layout destination{};
    std::uint32_t source_page = 0, destination_page = 0;
    std::uint32_t live_tokens = 0;  // rows the conversion reads and writes: tokens [0, live_tokens) of the page

    [[nodiscard]] STRIX_PKHY_HD const std::uint8_t* source_layer(std::uint32_t layer) const noexcept {
        return source_arena + source.layer_page_offset(source_page, layer);
    }
    [[nodiscard]] STRIX_PKHY_HD std::uint8_t* destination_layer(std::uint32_t layer) const noexcept {
        return destination_arena + destination.layer_page_offset(destination_page, layer);
    }
};
[[nodiscard]] inline PageMoveView demote_view(const std::uint8_t* bf16_arena, std::uint8_t* int8_arena,
    const pkv::HybridLayout& layout, const pkv::PageMove& move) noexcept {
    return {bf16_arena, int8_arena, layout.bf16, layout.int8, move.from_page, move.to_page, move.live_tokens};
}
[[nodiscard]] inline PageMoveView promote_view(const std::uint8_t* int8_arena, std::uint8_t* bf16_arena,
    const pkv::HybridLayout& layout, const pkv::PageMove& move) noexcept {
    return {int8_arena, bf16_arena, layout.int8, layout.bf16, move.from_page, move.to_page, move.live_tokens};
}

// One (token, kv head) row of a BF16 layer image into the int8 layer image; returns 0 or status_nonfinite.
STRIX_PKHY_HD inline unsigned demote_head_row(const std::uint8_t* source, const Layout& bf16, std::uint8_t* destination,
    const Layout& int8, std::uint32_t token, std::uint32_t kv_head) noexcept {
    namespace q8 = attn::kv_int8_token;
    const Geometry& g = bf16.geometry;
    unsigned status = 0U;
    for (std::uint32_t plane = 0; plane < 2U; ++plane) {
        const bool is_k = plane == kPlaneK;
        const std::uint8_t* from = source + (is_k ? bf16.k_offset : bf16.v_offset);
        std::uint8_t* to = destination + (is_k ? int8.k_offset : int8.v_offset);
        float amax = 0.0F;
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            const std::uint32_t element = is_k ? k_element(g, token, kv_head, f) : v_element(g, token, kv_head, f);
            const float x = detail::widen(detail::load16(from + 2U * element));
            amax = q8::max_step(amax, q8::magnitude(x, x));
        }
        const float s = q8::scale(amax);
        detail::store32(destination + int8.scale_offset + pkv::kScaleBytes * scale_element(g, plane, kv_head, token),
            __builtin_bit_cast(std::uint32_t, s));
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            const std::uint32_t element = is_k ? k_element(g, token, kv_head, f) : v_element(g, token, kv_head, f);
            const float x = detail::widen(detail::load16(from + 2U * element));
            to[element] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q8::code(x, s)));
        }
        if (!q8::finite(s)) status |= q8::status_nonfinite;
    }
    return status;
}
// One (token, kv head) row of an int8 layer image into the BF16 layer image.
STRIX_PKHY_HD inline void promote_head_row(const std::uint8_t* source, const Layout& int8, std::uint8_t* destination,
    const Layout& bf16, std::uint32_t token, std::uint32_t kv_head) noexcept {
    const Geometry& g = bf16.geometry;
    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
        detail::store16(destination + bf16.k_offset + 2U * k_element(g, token, kv_head, f),
            numeric::bf16_bits::float_to_bf16(load_k<LayoutKind::turbo_int8>(source, int8, token, kv_head, f)));
        detail::store16(destination + bf16.v_offset + 2U * v_element(g, token, kv_head, f),
            numeric::bf16_bits::float_to_bf16(load_v<LayoutKind::turbo_int8>(source, int8, token, kv_head, f)));
    }
}

// ---- host reference (also the oracle of the device kernels below) ----------------------------------------------------
// Rows are positions [first, first + rows) of BF16 pages; k and v are [rows][kv_heads][head_dim] canonical BF16 bits.
inline unsigned append_rows_reference(const HybridLayerView& view, std::uint32_t first, std::uint32_t rows,
    const std::uint16_t* k, const std::uint16_t* v) noexcept {
    if (!view.appendable(first, rows)) return kStatusPageKind;
    return append_rows_reference<LayoutKind::exact_bf16>(view.bf16_view(), first, rows, k, v);
}
// Reader values of positions [first, first + rows): k and v are [rows][kv_heads][head_dim] FP32.
inline void gather_rows_reference(const HybridLayerView& view, std::uint32_t first, std::uint32_t rows, float* k,
    float* v) noexcept {
    const Geometry& g = view.bf16.geometry;
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t h = 0; h < g.kv_heads; ++h)
            for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim + f;
                k[at] = load_k(view, first + r, h, f);
                v[at] = load_v(view, first + r, h, f);
            }
}
inline void seal_index_reference(const HybridLayerView& view, pkv::BlockRange blocks, const std::uint16_t* keys) noexcept {
    for (std::uint32_t b = blocks.first; b < blocks.end; ++b)
        store_index_key(view, b, keys + std::size_t{b - blocks.first} * view.bf16.geometry.index_elements);
}
// Every layer of one page. Returns the OR of the row status words.
inline unsigned demote_page_reference(const PageMoveView& move) noexcept {
    const Geometry& g = move.source.geometry;
    unsigned status = 0U;
    for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
        const std::uint8_t* source = move.source_layer(layer);
        std::uint8_t* destination = move.destination_layer(layer);
        for (std::uint32_t token = 0; token < move.live_tokens; ++token)
            for (std::uint32_t h = 0; h < g.kv_heads; ++h)
                status |= demote_head_row(source, move.source, destination, move.destination, token, h);
        for (std::uint32_t byte = 0; byte < move.source.index_bytes; ++byte)
            destination[move.destination.index_offset + byte] = source[move.source.index_offset + byte];
    }
    return status;
}
inline void promote_page_reference(const PageMoveView& move) noexcept {
    const Geometry& g = move.source.geometry;
    for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
        const std::uint8_t* source = move.source_layer(layer);
        std::uint8_t* destination = move.destination_layer(layer);
        for (std::uint32_t token = 0; token < move.live_tokens; ++token)
            for (std::uint32_t h = 0; h < g.kv_heads; ++h)
                promote_head_row(source, move.source, destination, move.destination, token, h);
        for (std::uint32_t byte = 0; byte < move.source.index_bytes; ++byte)
            destination[move.destination.index_offset + byte] = source[move.source.index_offset + byte];
    }
}

// ---- pre-softmax V-load hoist over a hybrid slot ------------------------------------------------------------------------
// The hoist of VLoadHoist with the load dispatched on the kind of the block's page: the staged values are the reader
// values of the page's form, the products and the order of the sums are unchanged.
struct HybridVLoadHoist {
    using Group = VLoadHoist<LayoutKind::exact_bf16>::Group;
    // Bytes and byte offset of the adjacent group of global block `block` in its own layer image.
    [[nodiscard]] STRIX_PKHY_HD static std::uint32_t group_bytes(const HybridLayerView& view, std::uint32_t block) noexcept {
        return view.is_int8(block * pkv::kBlockTokens) ? VLoadHoist<LayoutKind::turbo_int8>::group_bytes(view.int8)
                                                       : VLoadHoist<LayoutKind::exact_bf16>::group_bytes(view.bf16);
    }
    [[nodiscard]] STRIX_PKHY_HD static std::uint32_t group_offset(const HybridLayerView& view, std::uint32_t block,
        std::uint32_t kv_head, std::uint32_t feature) noexcept {
        const std::uint32_t pblk = block % pkv::kPageBlocks;
        return view.is_int8(block * pkv::kBlockTokens)
            ? VLoadHoist<LayoutKind::turbo_int8>::group_offset(view.int8, pblk, kv_head, feature)
            : VLoadHoist<LayoutKind::exact_bf16>::group_offset(view.bf16, pblk, kv_head, feature);
    }
    // Reader values of the first `tokens` (<= 4) tokens of global block `block`.
    [[nodiscard]] STRIX_PKHY_HD static Group load(const HybridLayerView& view, std::uint32_t block, std::uint32_t kv_head,
        std::uint32_t feature, std::uint32_t tokens) noexcept {
        Group group{};
        for (std::uint32_t tok = 0; tok < tokens && tok < pkv::kBlockTokens; ++tok)
            group.v[tok] = load_v(view, block * pkv::kBlockTokens + tok, kv_head, feature);
        return group;
    }
    [[nodiscard]] STRIX_PKHY_HD static float accumulate(float acc, const float* p, const Group& group,
        std::uint32_t tokens) noexcept {
        return VLoadHoist<LayoutKind::exact_bf16>::accumulate(acc, p, group, tokens);
    }
};

#if defined(__HIPCC__)
// ---- HIP kernels ------------------------------------------------------------------------------------------------------
// As the kernels of paged_kv_block_tiled.hpp: device memory, a page table that covers every addressed position, one
// slot and one layer per launch (a conversion: one page, every layer). Each (row, kv head) is one thread and runs the
// row statements above, so the bytes are the host reference's.
struct HybridAppendArgs {
    HybridLayerView view;
    const std::uint16_t* k = nullptr;  // [rows][kv_heads][head_dim] canonical BF16 bits
    const std::uint16_t* v = nullptr;
    unsigned* status = nullptr;        // optional
    std::uint32_t first = 0, rows = 0;
};
struct HybridGatherArgs {
    HybridLayerView view;
    float* k = nullptr;  // [rows][kv_heads][head_dim] reader values
    float* v = nullptr;
    std::uint32_t first = 0, rows = 0;
};
struct HybridSealArgs {
    HybridLayerView view;
    const std::uint16_t* keys = nullptr;  // [blocks][index_elements] BF16 bits
    std::uint32_t first_block = 0, blocks = 0;
};
struct PageMoveArgs {
    PageMoveView move;
    unsigned* status = nullptr;  // optional (demotion): OR of the row status words
};

template <unsigned Threads>
__global__ __launch_bounds__(Threads) void hybrid_gather_kernel(HybridGatherArgs a) {
    const Geometry& g = a.view.bf16.geometry;
    const std::uint32_t item = blockIdx.x * Threads + threadIdx.x;
    if (item >= a.rows * g.kv_heads) return;
    const std::uint32_t row = item / g.kv_heads, head = item % g.kv_heads, position = a.first + row;
    const std::size_t at = std::size_t{item} * g.head_dim;
    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
        a.k[at + f] = load_k(a.view, position, head, f);
        a.v[at + f] = load_v(a.view, position, head, f);
    }
}

// grid (blocks): one work-group copies one sealed key into the trailer entry of its page.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void hybrid_seal_index_kernel(HybridSealArgs a) {
    const Geometry& g = a.view.bf16.geometry;
    const std::uint32_t block = a.first_block + blockIdx.x;
    std::uint8_t* trailer = index_trailer(a.view, block);
    const std::uint16_t* key = a.keys + std::size_t{blockIdx.x} * g.index_elements;
    for (std::uint32_t e = threadIdx.x; e < g.index_elements; e += Threads)
        detail::store16(trailer + 2U * index_element(g, block % pkv::kPageBlocks, e), key[e]);
}

// grid over (layer, token, kv head) of one page.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void demote_page_kernel(PageMoveArgs a) {
    const Geometry& g = a.move.source.geometry;
    const std::uint32_t item = blockIdx.x * Threads + threadIdx.x;
    const std::uint32_t rows = a.move.live_tokens * g.kv_heads;
    if (item >= g.layers * rows) return;
    const std::uint32_t layer = item / rows, row = item % rows;
    const unsigned status = demote_head_row(a.move.source_layer(layer), a.move.source, a.move.destination_layer(layer),
        a.move.destination, row / g.kv_heads, row % g.kv_heads);
    if (status != 0U && a.status != nullptr) atomicOr(a.status, status);
}
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void promote_page_kernel(PageMoveArgs a) {
    const Geometry& g = a.move.source.geometry;
    const std::uint32_t item = blockIdx.x * Threads + threadIdx.x;
    const std::uint32_t rows = a.move.live_tokens * g.kv_heads;
    if (item >= g.layers * rows) return;
    const std::uint32_t layer = item / rows, row = item % rows;
    promote_head_row(a.move.source_layer(layer), a.move.source, a.move.destination_layer(layer), a.move.destination,
        row / g.kv_heads, row % g.kv_heads);
}
// grid (layers): one work-group copies the index trailer of one layer image.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void move_trailer_kernel(PageMoveArgs a) {
    const std::uint8_t* source = a.move.source_layer(blockIdx.x) + a.move.source.index_offset;
    std::uint8_t* destination = a.move.destination_layer(blockIdx.x) + a.move.destination.index_offset;
    for (std::uint32_t byte = threadIdx.x; byte < a.move.source.index_bytes; byte += Threads)
        destination[byte] = source[byte];
}

// Rows of BF16 pages through the exact_bf16 append kernel; an append into a middle page is refused.
inline hipError_t enqueue_hybrid_append(const HybridAppendArgs& a, hipStream_t stream) {
    if (!a.view.appendable(a.first, a.rows)) return hipErrorInvalidValue;
    AppendArgs append;
    append.view = a.view.bf16_view();
    append.k = a.k;
    append.v = a.v;
    append.status = a.status;
    append.first = a.first;
    append.rows = a.rows;
    return enqueue_append<LayoutKind::exact_bf16>(append, stream);
}
inline hipError_t enqueue_hybrid_gather(const HybridGatherArgs& a, hipStream_t stream) {
    const std::uint32_t items = a.rows * a.view.bf16.geometry.kv_heads;
    if (items == 0U) return hipSuccess;
    hybrid_gather_kernel<kRowThreads><<<(items + kRowThreads - 1U) / kRowThreads, kRowThreads, 0, stream>>>(a);
    return hipGetLastError();
}
inline hipError_t enqueue_hybrid_seal_index(const HybridSealArgs& a, hipStream_t stream) {
    if (a.blocks == 0U) return hipSuccess;
    hybrid_seal_index_kernel<kSealThreads><<<a.blocks, kSealThreads, 0, stream>>>(a);
    return hipGetLastError();
}
namespace detail {
[[nodiscard]] inline bool page_move_valid(const PageMoveView& move, LayoutKind from, LayoutKind to) noexcept {
    return move.source.kind == from && move.destination.kind == to && move.live_tokens <= pkv::kPageTokens &&
           move.source.index_bytes == move.destination.index_bytes;
}
}  // namespace detail
// One page, every layer: rows, then the index trailer.
inline hipError_t enqueue_demote_page(const PageMoveArgs& a, hipStream_t stream) {
    if (!detail::page_move_valid(a.move, LayoutKind::exact_bf16, LayoutKind::turbo_int8)) return hipErrorInvalidValue;
    const Geometry& g = a.move.source.geometry;
    const std::uint32_t items = g.layers * a.move.live_tokens * g.kv_heads;
    if (items != 0U) {
        demote_page_kernel<kRowThreads><<<(items + kRowThreads - 1U) / kRowThreads, kRowThreads, 0, stream>>>(a);
        if (const hipError_t error = hipGetLastError(); error != hipSuccess) return error;
    }
    move_trailer_kernel<kSealThreads><<<g.layers, kSealThreads, 0, stream>>>(a);
    return hipGetLastError();
}
inline hipError_t enqueue_promote_page(const PageMoveArgs& a, hipStream_t stream) {
    if (!detail::page_move_valid(a.move, LayoutKind::turbo_int8, LayoutKind::exact_bf16)) return hipErrorInvalidValue;
    const Geometry& g = a.move.source.geometry;
    const std::uint32_t items = g.layers * a.move.live_tokens * g.kv_heads;
    if (items != 0U) {
        promote_page_kernel<kRowThreads><<<(items + kRowThreads - 1U) / kRowThreads, kRowThreads, 0, stream>>>(a);
        if (const hipError_t error = hipGetLastError(); error != hipSuccess) return error;
    }
    move_trailer_kernel<kSealThreads><<<g.layers, kSealThreads, 0, stream>>>(a);
    return hipGetLastError();
}
#endif  // __HIPCC__

}  // namespace strix::attn_core::paged_kv_block_tiled

#undef STRIX_PKHY_HD
