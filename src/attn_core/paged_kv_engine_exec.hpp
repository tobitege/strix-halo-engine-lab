#pragma once
// Page work of the paged KV engine binding (strix/attn_core/paged_kv_engine_adapter.hpp) on the existing statements:
// one entry per kind of work, dispatched on the bound mode to the form statements of attn_core/paged_kv_block_tiled.hpp
// (uniform modes) or attn_core/paged_kv_hybrid.hpp (fast_hybrid_int8). No arithmetic of its own.
//
//   store_rows   the rows append() returned, from canonical BF16 bits [rows][kv_heads][head_dim] (K and V)
//   demote_page  one move of Commit::demotions (every layer of the page)
//   seal_index   the pooled keys of Commit::seal, addressed with the slot's view after the commit
//   promote_page the move of Rewind::promotion
//   gather_rows  reader values [rows][kv_heads][head_dim] FP32 of live positions
//
// `*_reference` runs on host arenas and is the oracle; `enqueue_*` (HIP) launches the kernels on a stream with device
// arenas and a device copy of the slot's page table. Both take the same Target, so a binding addresses host and device
// the same way. The order of a commit is the adapter's: demotions, then the seal, each before any later store.
#include "attn_core/paged_kv_hybrid.hpp"
#include "strix/attn_core/paged_kv_engine_adapter.hpp"

#include <cstdint>

namespace strix::attn_core::paged_kv_engine {

namespace bt = strix::attn_core::paged_kv_block_tiled;

// The arenas of one backend. `middle` is the int8 arena of a hybrid (unused otherwise).
struct Arenas {
    std::uint8_t* primary = nullptr;
    std::uint8_t* middle = nullptr;
};
// One layer of one slot on one backend: the page table lives beside the arenas (host span data, or its device copy).
struct Target {
    Arenas arenas{};
    const std::uint32_t* page_table = nullptr;
    std::uint32_t layer = 0;
    std::uint32_t demoted_end = 0;  // SlotView::demoted_end of the same table epoch as page_table
};

[[nodiscard]] inline bt::LayerView uniform_view(const PagedKvEngineAdapter& adapter, const Target& target) noexcept {
    return {target.arenas.primary, target.page_table, adapter.primary_layout(), target.layer};
}
[[nodiscard]] inline bt::HybridLayerView hybrid_view(const PagedKvEngineAdapter& adapter, const Target& target) {
    return bt::make_hybrid_view(target.arenas.primary, target.arenas.middle, target.page_table, adapter.hybrid_layout(),
        target.layer, target.demoted_end);
}

// ---- host reference -------------------------------------------------------------------------------------------------
// Returns the OR of the row status words (0, kv_int8_token::status_nonfinite, bt::kStatusPageKind).
inline unsigned store_rows_reference(const PagedKvEngineAdapter& adapter, const Target& target, Rows rows,
    const std::uint16_t* k, const std::uint16_t* v) {
    switch (adapter.mode()) {
        case pkv::Mode::exact_bf16:
            return bt::append_rows_reference<pkv::LayoutKind::exact_bf16>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::fast_f16v:
            return bt::append_rows_reference<pkv::LayoutKind::fast_f16v>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::turbo_int8:
            return bt::append_rows_reference<pkv::LayoutKind::turbo_int8>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::fast_hybrid_int8:
            return bt::append_rows_reference(hybrid_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::off: break;
    }
    return bt::kStatusPageKind;
}
inline void gather_rows_reference(const PagedKvEngineAdapter& adapter, const Target& target, Rows rows, float* k,
    float* v) {
    switch (adapter.mode()) {
        case pkv::Mode::exact_bf16:
            return bt::gather_rows_reference<pkv::LayoutKind::exact_bf16>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::fast_f16v:
            return bt::gather_rows_reference<pkv::LayoutKind::fast_f16v>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::turbo_int8:
            return bt::gather_rows_reference<pkv::LayoutKind::turbo_int8>(uniform_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::fast_hybrid_int8:
            return bt::gather_rows_reference(hybrid_view(adapter, target), rows.first, rows.count, k, v);
        case pkv::Mode::off: break;
    }
}
// keys [blocks.count()][index_elements] BF16 bits.
inline void seal_index_reference(const PagedKvEngineAdapter& adapter, const Target& target, pkv::BlockRange blocks,
    const std::uint16_t* keys) {
    if (adapter.is_hybrid()) bt::seal_index_reference(hybrid_view(adapter, target), blocks, keys);
    else bt::seal_index_reference(uniform_view(adapter, target), blocks, keys);
}
// Pooled key bits of a sealed block (block < SlotView::sealed_blocks).
[[nodiscard]] inline std::uint16_t load_index_bits(const PagedKvEngineAdapter& adapter, const Target& target,
    std::uint32_t block, std::uint32_t element) {
    return adapter.is_hybrid() ? bt::load_index_bits(hybrid_view(adapter, target), block, element)
                               : bt::load_index_bits(uniform_view(adapter, target), block, element);
}
inline unsigned demote_page_reference(const PagedKvEngineAdapter& adapter, const Arenas& arenas, const pkv::PageMove& move) {
    return bt::demote_page_reference(bt::demote_view(arenas.primary, arenas.middle, adapter.hybrid_layout(), move));
}
inline void promote_page_reference(const PagedKvEngineAdapter& adapter, const Arenas& arenas, const pkv::PageMove& move) {
    bt::promote_page_reference(bt::promote_view(arenas.middle, arenas.primary, adapter.hybrid_layout(), move));
}

#if defined(__HIPCC__)
// ---- HIP ------------------------------------------------------------------------------------------------------------
// k, v, keys and status are device memory; Target::page_table is the device copy of the slot's table.
inline hipError_t enqueue_store_rows(const PagedKvEngineAdapter& adapter, const Target& target, Rows rows,
    const std::uint16_t* k, const std::uint16_t* v, unsigned* status, hipStream_t stream) {
    if (adapter.is_hybrid()) {
        bt::HybridAppendArgs args;
        args.view = hybrid_view(adapter, target);
        args.k = k;
        args.v = v;
        args.status = status;
        args.first = rows.first;
        args.rows = rows.count;
        return bt::enqueue_hybrid_append(args, stream);
    }
    bt::AppendArgs args;
    args.view = uniform_view(adapter, target);
    args.k = k;
    args.v = v;
    args.status = status;
    args.first = rows.first;
    args.rows = rows.count;
    switch (adapter.mode()) {
        case pkv::Mode::exact_bf16: return bt::enqueue_append<pkv::LayoutKind::exact_bf16>(args, stream);
        case pkv::Mode::fast_f16v: return bt::enqueue_append<pkv::LayoutKind::fast_f16v>(args, stream);
        case pkv::Mode::turbo_int8: return bt::enqueue_append<pkv::LayoutKind::turbo_int8>(args, stream);
        case pkv::Mode::fast_hybrid_int8:
        case pkv::Mode::off: break;
    }
    return hipErrorInvalidValue;
}
inline hipError_t enqueue_gather_rows(const PagedKvEngineAdapter& adapter, const Target& target, Rows rows, float* k,
    float* v, hipStream_t stream) {
    if (adapter.is_hybrid()) {
        bt::HybridGatherArgs args;
        args.view = hybrid_view(adapter, target);
        args.k = k;
        args.v = v;
        args.first = rows.first;
        args.rows = rows.count;
        return bt::enqueue_hybrid_gather(args, stream);
    }
    bt::GatherArgs args;
    args.view = uniform_view(adapter, target);
    args.k = k;
    args.v = v;
    args.first = rows.first;
    args.rows = rows.count;
    switch (adapter.mode()) {
        case pkv::Mode::exact_bf16: return bt::enqueue_gather<pkv::LayoutKind::exact_bf16>(args, stream);
        case pkv::Mode::fast_f16v: return bt::enqueue_gather<pkv::LayoutKind::fast_f16v>(args, stream);
        case pkv::Mode::turbo_int8: return bt::enqueue_gather<pkv::LayoutKind::turbo_int8>(args, stream);
        case pkv::Mode::fast_hybrid_int8:
        case pkv::Mode::off: break;
    }
    return hipErrorInvalidValue;
}
inline hipError_t enqueue_seal_index(const PagedKvEngineAdapter& adapter, const Target& target, pkv::BlockRange blocks,
    const std::uint16_t* keys, hipStream_t stream) {
    if (adapter.is_hybrid()) {
        bt::HybridSealArgs args;
        args.view = hybrid_view(adapter, target);
        args.keys = keys;
        args.first_block = blocks.first;
        args.blocks = blocks.count();
        return bt::enqueue_hybrid_seal_index(args, stream);
    }
    bt::SealArgs args;
    args.view = uniform_view(adapter, target);
    args.keys = keys;
    args.first_block = blocks.first;
    args.blocks = blocks.count();
    return bt::enqueue_seal_index(args, stream);
}
inline hipError_t enqueue_demote_page(const PagedKvEngineAdapter& adapter, const Arenas& arenas, const pkv::PageMove& move,
    unsigned* status, hipStream_t stream) {
    bt::PageMoveArgs args;
    args.move = bt::demote_view(arenas.primary, arenas.middle, adapter.hybrid_layout(), move);
    args.status = status;
    return bt::enqueue_demote_page(args, stream);
}
inline hipError_t enqueue_promote_page(const PagedKvEngineAdapter& adapter, const Arenas& arenas, const pkv::PageMove& move,
    hipStream_t stream) {
    bt::PageMoveArgs args;
    args.move = bt::promote_view(arenas.middle, arenas.primary, adapter.hybrid_layout(), move);
    return bt::enqueue_promote_page(args, stream);
}
#endif  // __HIPCC__

}  // namespace strix::attn_core::paged_kv_engine
