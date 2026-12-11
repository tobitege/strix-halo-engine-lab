#pragma once
// Compiled geometry of the HIP QSA path (src/hip_indexed_attention_launcher.hip and its hip_qsa_*.inc bodies), read
// from the model spec: models/*.toml -> strix-model-gen -> include/strix/model_data/<model>.hpp. kDescribed lists the
// models that run this path; every kernel constant below (head width, indexer heads x width, budget, compression
// ratio, layer capacity) is derived from that list, and the runtime admissions use the same predicates, so admission
// and dispatch cannot disagree. A model whose value differs from a fixed-width body's constant fails the static_assert
// here (extend the body to a template on that value first) instead of being silently refused or misread.
// Host and device: plain constexpr values, no SDK types.
#include <cstdint>
#include <string_view>

#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

namespace strix::qsa_shape {

struct Shape {
    std::string_view name;
    std::uint32_t hidden, layers;
    std::uint32_t heads, kv_heads, head_dim;
    std::uint32_t index_heads, index_kv_heads, index_head_dim;
    std::uint32_t budget, compress_ratio;

    [[nodiscard]] constexpr std::uint32_t index_q_width() const { return index_heads * index_head_dim; }  // query role
    [[nodiscard]] constexpr std::uint32_t index_k_width() const { return index_kv_heads * index_head_dim; } // key role
};

#define STRIX_QSA_SHAPE_ROW(NS)                                                                                       \
    Shape {                                                                                                          \
        NS::name, ::strix::model::narrow<std::uint32_t>(NS::dims::hidden),                                           \
            ::strix::model::narrow<std::uint32_t>(NS::dims::layers),                                                 \
            ::strix::model::narrow<std::uint32_t>(NS::dims::n_heads),                                                \
            ::strix::model::narrow<std::uint32_t>(NS::dims::n_kv_heads),                                             \
            ::strix::model::narrow<std::uint32_t>(NS::dims::head_dim),                                               \
            ::strix::model::narrow<std::uint32_t>(NS::indexer::n_heads),                                             \
            ::strix::model::narrow<std::uint32_t>(NS::indexer::kv_heads),                                            \
            ::strix::model::narrow<std::uint32_t>(NS::indexer::head_dim),                                            \
            ::strix::model::narrow<std::uint32_t>(NS::indexer::budget),                                              \
            ::strix::model::narrow<std::uint32_t>(NS::indexer::compress_ratio)                                       \
    }
// Models on the HIP QSA path today.
inline constexpr Shape kDescribed[] = {
    STRIX_QSA_SHAPE_ROW(::strix::model_data::qwen3_8_flash_next),
    STRIX_QSA_SHAPE_ROW(::strix::model_data::qwen4_35b_a3b),
};
#undef STRIX_QSA_SHAPE_ROW

namespace detail {
// The value every described model shares for one field; a disagreement is a compile error (non-constexpr call).
inline void described_models_disagree() {}
template <class F> constexpr std::uint32_t common(F field) {
    const auto value = field(kDescribed[0]);
    for (const auto& s : kDescribed)
        if (field(s) != value) described_models_disagree();
    return value;
}
template <class F> constexpr std::uint32_t maximum(F field) {
    std::uint32_t value = 0U;
    for (const auto& s : kDescribed) value = field(s) > value ? field(s) : value;
    return value;
}
} // namespace detail

// Fixed-width bodies (compile-time constants of the kernels).
inline constexpr std::uint32_t kHeadDim = detail::common([](const Shape& s) { return s.head_dim; });
inline constexpr std::uint32_t kIndexHeads = detail::common([](const Shape& s) { return s.index_heads; });
inline constexpr std::uint32_t kIndexKvHeads = detail::common([](const Shape& s) { return s.index_kv_heads; });
inline constexpr std::uint32_t kIndexHeadDim = detail::common([](const Shape& s) { return s.index_head_dim; });
inline constexpr std::uint32_t kBudget = detail::common([](const Shape& s) { return s.budget; });
inline constexpr std::uint32_t kCompressRatio = detail::common([](const Shape& s) { return s.compress_ratio; });
// Capacity bounds (per-layer statistics slots): the deepest described model.
inline constexpr std::uint32_t kMaxLayers = detail::maximum([](const Shape& s) { return s.layers; });
// One pooled indexer key: the key role (kv heads x width) as BF16 bytes.
inline constexpr std::uint32_t kPoolEntryBytes = kIndexKvHeads * kIndexHeadDim * 2U;

// Two pairs of compute waves consume four rows by eight query heads of one KV head.
[[nodiscard]] constexpr bool prefill_eight_heads(std::uint64_t heads, std::uint64_t kv_heads,
    std::uint64_t head_dim) noexcept {
    return head_dim == kHeadDim && kv_heads && heads % kv_heads == 0U && heads / kv_heads == 8U;
}

// The eight-head tile (TR 4, G 2) over kv-int8-tok-v1 rows is the same attend_kernel body with its Int8 loaders (it is
// not a second kernel). It is a FAST lever of its own (STRIX_QSA_EIGHT_HEADS_INT8, default off) until gate v2 passes
// for the combination: FP16 KV is admitted as before, Int8 KV only with the lever.
[[nodiscard]] constexpr bool prefill_eight_heads_kv_admitted(bool int8_kv, bool int8_lever) noexcept {
    return !int8_kv || int8_lever;
}

// Specialised decode / prefill forms (grouped heads, hierarchy, ratio-four scratch): the budget and ratio they fix.
[[nodiscard]] constexpr bool selection_compiled(std::uint64_t budget, std::uint64_t compress_ratio) {
    return budget == kBudget && compress_ratio == kCompressRatio;
}
// Pooled indexer score / committed pool bodies: indexer heads x width they fix.
[[nodiscard]] constexpr bool index_compiled(std::uint64_t index_heads, std::uint64_t index_head_dim) {
    return index_heads == kIndexHeads && index_head_dim == kIndexHeadDim;
}

// Indexer projection WMMA (qsa_index::rows_wmma_body, src/hip_qsa_prefill_index.inc): the body takes the hidden width
// at runtime in K32 slabs and writes 64-column tiles, each from one matrix of the group; the group must be exactly the
// indexer roles of a described model: [key] (query skipped) or [query, key], segment ends from heads x head width.
inline constexpr std::uint32_t kIndexWmmaK = 32U, kIndexWmmaTile = 64U;
[[nodiscard]] constexpr bool index_wmma_geometry(std::uint32_t hidden, std::uint32_t count, std::uint32_t end0,
    std::uint32_t end1) {
    for (const auto& s : kDescribed) {
        if (hidden != s.hidden) continue;
        if (count == 1U && end0 == s.index_k_width()) return true;
        if (count == 2U && end0 == s.index_q_width() && end1 == s.index_q_width() + s.index_k_width()) return true;
    }
    return false;
}
consteval bool index_wmma_body_admits_described() {
    for (const auto& s : kDescribed)
        if (s.hidden % kIndexWmmaK || s.index_q_width() % kIndexWmmaTile || s.index_k_width() % kIndexWmmaTile) return false;
    return true;
}
static_assert(index_wmma_body_admits_described(), "a described indexer geometry does not fit the WMMA K32 slabs / 64-column tiles");

} // namespace strix::qsa_shape
