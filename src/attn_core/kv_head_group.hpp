#pragma once
// Host-only choice of G, the query heads per wave (score) or per block (value/gate output) of the KV-head-grouped
// selected-attention kernels. Usable from plain C++ without HIP headers. Per (row, head, slot) the grouped kernels
// compute the products, pairings and chains of the per-head kernels, so G changes speed only, never the result.
#include <initializer_list>

namespace strix::attn_core {

// Group sizes the device kernels are instantiated for.
constexpr bool kv_head_group_admitted(int g) {
    return g == 2 || g == 3 || g == 4 || g == 6 || g == 8 || g == 12;
}

// requested: the switch value (STRIX_QSA_PREFILL_GROUP / STRIX_QSA_PREFILL_OUT_GROUP), -1 when unset.
// 0 = the per-head kernels; an admitted G is used as given (the caller still requires per_kv % G == 0).
// Unset or not admitted: the largest admitted divisor of the query heads per KV head (12 at 24 / 2, 8 at 16 / 2),
// so every query head of a KV head shares each K / V row load; 0 when none divides.
constexpr unsigned kv_head_group(int requested, unsigned per_kv) {
    if (requested == 0 || kv_head_group_admitted(requested)) return static_cast<unsigned>(requested);
    for (const unsigned g : {12U, 8U, 6U, 4U, 3U, 2U})
        if (per_kv != 0U && per_kv % g == 0U) return g;
    return 0U;
}

// Default of every G switch (unset): the shape picks G. A fixed default such as 12 declines a model whose query
// heads per KV head it does not divide (8 at 16 / 2 -> per-head kernels, every K / V row loaded once per head).
inline constexpr int kv_head_group_default = -1;
static_assert(kv_head_group(kv_head_group_default, 8U) == 8U && kv_head_group(kv_head_group_default, 12U) == 12U &&
                  kv_head_group(kv_head_group_default, 6U) == 6U && kv_head_group(kv_head_group_default, 0U) == 0U,
              "the unset G is the largest admitted divisor of the query heads per KV head");

// G of the operand-pinned verify-window score (STRIX_QSA_WINDOW_ATTN_V2): every query head of a KV head in one
// wave, for the per-KV head counts that kernel is instantiated for (12 at 24 / 2, 8 at 16 / 2); 0 = not admitted
// (the per-head window score runs).
constexpr unsigned window_score_group(unsigned per_kv) {
    for (const unsigned g : {12U, 8U})
        if (per_kv != 0U && per_kv % g == 0U) return g;
    return 0U;
}
// Relative-bias prefill keeps four waves per query head. A group of three
// shares the K/V tile across twelve waves on the gfx1151 candidate.
constexpr unsigned relative_prefill_kv_group(bool requested, bool gfx1151, unsigned dim, unsigned per_kv) {
    return requested && gfx1151 && dim == 128U && per_kv == 3U ? per_kv : 1U;
}

} // namespace strix::attn_core
