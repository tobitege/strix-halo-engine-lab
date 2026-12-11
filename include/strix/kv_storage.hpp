#pragma once
// K/V cache storage classes: one policy for TARGET caches and DRAFTER caches on every backend.
//
// A form names how one cache stores its K/V rows; the device bodies that write and read each form live in the backend's
// shared attention home and are selected as a trait of the shared kernel entry (CUDA: cuda_core::attention_decode_kv), never
// as a model-local copy.
//   bf16        canonical BF16 rows (every backend).
//   int8_token  kv-int8-tok-v1: per (token, kv head, K/V half) int8 codes rint(x / s), s = absmax / 127, one FP32 scale
//               (HIP sparse QSA walk; strix/model_contract.hpp: AttentionKvStorage is this Form, the Qwen contract
//               admits bf16 and int8_token).
//   e4m3_token  per (token, kv head) e4m3 codes of x / s, s = absmax / 448, one FP32 scale for K and one for V (CUDA
//               cuda_core::KvShadowE4m3: attn8 prefill, attention_decode8 through attention_decode_kv).
//   e4m3_e8m0_g32     E4M3 codes with a power-of-two exponent for each group of 32.
//   nvfp4_g16_row     E2M1 codes with one E4M3 scale per group of 16 and an outer FP32 power of two per row/head.
//   nvfp4_g16_paged   E2M1 codes with one E4M3 scale per group of 16 in 16-token pages.
//
// Role decides what a non-BF16 form may change. A TARGET cache feeds the logits: its form is part of the arithmetic identity
// and is a FAST lever behind the quality gate. A DRAFT cache feeds only a drafter whose proposals pass exact verification
// against the target (greedy prefix match on the target's own logits): its form can move acceptance, never the emitted ids,
// so it is allowed in every tier and never enters an identity string.
//
// Per-channel key layouts (4-bit keys need them: per-token 4-bit keys lose most of the score signal on keys with outlier
// channels, see tests/kv_storage_tests.cpp) are not a form here: no backend has a reader for them.
#include "strix/lowprec/contract.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace strix::kv {

enum class Form : std::uint32_t {
    bf16 = 0, int8_token = 1, e4m3_token = 2, e4m3_e8m0_g32 = 3, nvfp4_g16_row = 4, int4_g16 = 5,
    nvfp4_g16_paged = 6
};
inline constexpr unsigned nvfp4_paged_head_alignment = 128U;
inline constexpr unsigned nvfp4_page_rows = 16U;
enum class Role : std::uint32_t { target = 0, draft = 1 };

struct Shape {
    std::uint32_t kv_heads = 0, head_dim = 0;
};

[[nodiscard]] constexpr lowprec::Operand operand(Form f) noexcept {
    using enum lowprec::ScaleGranularity;
    using lowprec::Format;
    using lowprec::ScaleEncoding;
    switch (f) {
        case Form::bf16: return {Format::bf16};
        case Form::int8_token: return {Format::int8, {token_head, ScaleEncoding::fp32}};
        case Form::e4m3_token: return {Format::fp8_e4m3, {token_head, ScaleEncoding::fp32}};
        case Form::e4m3_e8m0_g32: return {Format::fp8_e4m3, {group, ScaleEncoding::e8m0, 32U}};
        case Form::int4_g16: return {Format::int4, {group, ScaleEncoding::fp16, 16U}};
        case Form::nvfp4_g16_paged: return {Format::nvfp4};
        case Form::nvfp4_g16_row: {
            lowprec::Operand op{Format::nvfp4};
            op.scales.outer = row;
            return op;
        }
    }
    return {Format::int32};
}

struct HeadRowBytes {
    std::uint64_t codes = 0, scales = 0, outer = 0;
    [[nodiscard]] constexpr std::uint64_t payload() const noexcept { return codes + scales + outer; }
};

[[nodiscard]] constexpr HeadRowBytes head_row_bytes(Form f, std::uint32_t dim) noexcept {
    const auto op = operand(f);
    if (dim == 0U || !lowprec::valid(op) ||
        (f == Form::nvfp4_g16_paged && dim % nvfp4_paged_head_alignment != 0U)) return {};
    const auto info = lowprec::format_info(op.format);
    using lowprec::ScaleEncoding;
    using lowprec::ScaleGranularity;
    const auto count = op.scales.granularity == ScaleGranularity::group
                           ? 1U + (dim - 1U) / op.scales.group_size : 1U;
    const auto scale_bytes = op.scales.encoding == ScaleEncoding::none ? 0U :
                             op.scales.encoding == ScaleEncoding::fp32 ? sizeof(float) :
                             op.scales.encoding == ScaleEncoding::fp16 ? sizeof(std::uint16_t) : 1U;
    return {(std::uint64_t{dim} * info.bits_per_value + 7U) / 8U, count * scale_bytes,
            op.scales.outer == ScaleGranularity::row ? sizeof(float) : 0U};
}

// Logical payload of one token of K and V. Zero indicates invalid geometry or overflow.
[[nodiscard]] constexpr std::uint64_t bytes_per_token(Form f, Shape s) noexcept {
    const auto both_heads = 2U * head_row_bytes(f, s.head_dim).payload();
    if (s.kv_heads == 0U || both_heads > UINT64_MAX / s.kv_heads) return 0;
    return both_heads * s.kv_heads;
}

// Canonical addressable slab. Each operand has separate code, scale and outer
// arrays in [head][physical row] order. Each page spans consecutive physical
// rows in all arrays. K and V use distinct instances of this layout.
struct PlaneLayout {
    Form form{};
    Shape shape{};
    std::uint32_t rows = 0;
    HeadRowBytes row{};
    std::uint64_t scale_offset = 0, outer_offset = 0, bytes = 0;

    [[nodiscard]] lowprec::OperandView view(const void* base) const noexcept {
        if (!base || bytes == 0U) return {};
        const auto* p = static_cast<const std::uint8_t*>(base);
        return {p, row.scales != 0U ? p + scale_offset : nullptr,
                row.outer != 0U ? reinterpret_cast<const float*>(p + outer_offset) : nullptr, nullptr,
                static_cast<std::size_t>(row.codes), static_cast<std::size_t>(row.codes * rows),
                static_cast<std::size_t>(row.scales), static_cast<std::size_t>(row.scales * rows), 0,
                static_cast<std::size_t>(row.outer), static_cast<std::size_t>(row.outer * rows)};
    }
};

[[nodiscard]] constexpr std::optional<PlaneLayout> plane_layout(Form f, Shape s, std::uint32_t rows) noexcept {
    const auto row = head_row_bytes(f, s.head_dim);
    const auto n = std::uint64_t{s.kv_heads} * rows;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto alignment = alignof(float);
    if (row.codes == 0U || n == 0U || n > (limit - 2U * (alignment - 1U)) / row.payload()) return std::nullopt;
    const auto align = [](std::uint64_t end) { return (end + alignment - 1U) / alignment * alignment; };
    const auto end_codes = n * row.codes;
    const auto encoding = operand(f).scales.encoding;
    const auto scale_alignment = encoding == lowprec::ScaleEncoding::fp32 ? sizeof(float)
                               : encoding == lowprec::ScaleEncoding::fp16 ? sizeof(std::uint16_t) : 1U;
    const auto scale_offset = (end_codes + scale_alignment - 1U) / scale_alignment * scale_alignment;
    const auto end_scales = scale_offset + n * row.scales;
    const auto outer_offset = row.outer != 0U ? align(end_scales) : end_scales;
    return PlaneLayout{f, s, rows, row, scale_offset, outer_offset, outer_offset + n * row.outer};
}

// Whether storing a cache of this role in this form can change the emitted token ids.
[[nodiscard]] constexpr bool changes_output(Form f, Role r) noexcept { return r == Role::target && f != Form::bf16; }

// Whether a tier admits the form for the role: exact tiers take only forms that cannot change the output.
[[nodiscard]] constexpr bool allowed(Form f, Role r, bool fast_tier) noexcept {
    if (fast_tier) return true;
    if (f == Form::e4m3_e8m0_g32 || f == Form::nvfp4_g16_row || f == Form::nvfp4_g16_paged) return false;
    return !changes_output(f, r); // Published token-scale draft identities retain their admission contract.
}

[[nodiscard]] constexpr std::string_view name(Form f) noexcept {
    switch (f) {
        case Form::bf16: return "bf16";
        case Form::int8_token: return "kv-int8-tok-v1";
        case Form::int4_g16: return "kv-int4-g16-f16-v1";
        case Form::e4m3_token: return "kv-e4m3-tok-v1";
        case Form::e4m3_e8m0_g32: return "kv-e4m3-e8m0-g32-pow2-v1";
        case Form::nvfp4_g16_row: return "kv-nvfp4-g16-row-pow2-v1";
        case Form::nvfp4_g16_paged: return "kv-nvfp4-g16-paged16-mae-v1";
    }
    return "?";
}

// Writer variants of a form: the same layout and reader, another writer and form identity. The serve resolver picks one
// per process from the K/V resolution (serve::resident_kv_writer; CLI = server) and the CUDA K/V writers and readers
// take it as a template argument (VisitKvRows::writer). A variant applies only to its own form (effective_writer).
//   standard     the form's own writer (kv-nvfp4-g16-paged16-mae-v1 for nvfp4_g16_paged, scaled E4M3 for e4m3_e8m0_g32).
//   nvfp4_recip  reciprocal-scale NVFP4 writer on nvfp4_g16_paged (kv-nvfp4-g16-paged16-mae-v2, opt-in).
//   fp8_unit     unit-scale E4M3 KV rows on the e4m3_e8m0_g32 row allocation (kv-fp8-e4m3-unit-v1, explicit only).
enum class Writer : std::uint8_t { standard = 0, nvfp4_recip = 1, fp8_unit = 2 };
inline constexpr std::string_view kNvfp4PagedRecipName = "kv-nvfp4-g16-paged16-mae-v2";
inline constexpr std::string_view kFp8UnitName = "kv-fp8-e4m3-unit-v1";

[[nodiscard]] constexpr Writer effective_writer(Form f, Writer w) noexcept {
    if (w == Writer::nvfp4_recip && f == Form::nvfp4_g16_paged) return w;
    if (w == Writer::fp8_unit && f == Form::e4m3_e8m0_g32) return w;
    return Writer::standard;
}

// The process K/V writer. One resolved K/V configuration per process: the Inkling CLI and server resolve --kv once
// and bind it here before any cache plan is built (kv::effective_writer then applies it only to its own form, so a
// drafter or another engine with a different form keeps its standard writer). A second, different binding in the same
// process is refused (bind_process_writer), so no instance can inherit another configuration's writer.
namespace detail {
inline Writer& process_writer_slot() noexcept {
    static Writer writer = Writer::standard;
    return writer;
}
inline bool& process_writer_bound() noexcept {
    static bool bound = false;
    return bound;
}
}  // namespace detail
[[nodiscard]] inline Writer process_writer() noexcept { return detail::process_writer_slot(); }
// Returns false (and keeps the first binding) when the process already bound a different writer.
[[nodiscard]] inline bool bind_process_writer(Writer w) noexcept {
    if (detail::process_writer_bound() && detail::process_writer_slot() != w) return false;
    detail::process_writer_slot() = w;
    detail::process_writer_bound() = true;
    return true;
}

// CLI word of a draft / target cache form: "bf16" or "kv8" (the backend's 8-bit token form: e4m3_token on CUDA, int8_token
// on HIP, where gfx1151 has no FP8). nullopt for any other word.
[[nodiscard]] constexpr std::optional<Form> parse(std::string_view word, Form eight_bit) noexcept {
    if (word == "bf16") return Form::bf16;
    if (word == "kv8") return eight_bit;
    return std::nullopt;
}

}  // namespace strix::kv
