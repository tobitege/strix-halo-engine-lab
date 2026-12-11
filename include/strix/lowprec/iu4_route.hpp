#pragma once
// One IU4 low-bit operation contract for every engine.
// Home: shared (host, backend-neutral). Kernel bodies stay in the backends' shared homes; engines keep data only.
//
// IU4 is weight::DecoderFormat::iu4_g64: signed 4-bit codes with one binary16 scale per 64 consecutive inputs
// (34 bytes per 64 weights, 4.25 bits per weight, from the decoder table). An engine binds IU4 through ONE profile
// lever row of its own table plus one Row here (data, next to that table): the lever value that runs IU4, the shared
// kernel family per phase, how the IU4 image is held and the stored source format it stands in for.
//
// Read rule. A decode step streams every weight it touches once, so a decode IU4 image pays in bytes only when it is
// smaller than the stored pack (Q8_0 8.5 bpw -> 0.5x). On a 2-4 bit source (EXL3 K2-K4, IQ2_XXS, Q2_K) it reads the
// same or more bytes, and only a decode timing receipt (a compute-bound incumbent) can justify it. Prefill IU4 is a
// compute-format change (integer W4A4 tiles): bytes never decide it, a prefill timing receipt does (the sealed bands of
// profile::moe_prefill). audit() refuses a profile column that selects IU4 against this rule; each engine
// static_asserts its rows, so the rule holds at compile time for every bound engine.
#include "strix/engine_profile.hpp"
#include "strix/weight/decoder.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace strix::lowprec::iu4 {

// Shared kernel family of one phase (the identity of each value stays in the engine's lever row).
enum class Kernel : std::uint8_t {
    none,
    dense_w4a16_rows,    // dense projection rows, IU4 weights x FP16 activations (decode step and verify windows)
    grouped_w4a16,       // grouped routed experts, W4A16 device trait of the grouped decode kernel
    grouped_iu4a4,       // grouped routed experts, integer IU4 x A4 tiles (prefill)
    grouped_iu4_direct,  // grouped routed experts, stored low-bit codes decoded to IU4 inside the product (no image)
};

// How the IU4 image is held.
enum class Residency : std::uint8_t {
    copy,      // resident beside the stored pack (both in memory)
    replaces,  // resident; the stored pack of those matrices is released at load
    jit,       // converted per prefill into reusable layer slots; decode keeps the stored pack
    direct,    // no image: the product decodes the stored codes
};

struct Source {
    weight::DecoderFormat format = weight::DecoderFormat::none;
    unsigned rate_bits = 0;     // variable-rate trellis formats (EXL3 K); 0 for fixed-rate formats
    double sidecar_bits = 0.0;  // per-weight bits held outside the decoder block (e.g. NVFP4 group scales)
};

// Stored bits per weight of a source, from the decoder table. 0 when the table does not size it.
[[nodiscard]] constexpr double bits_per_weight(Source source) noexcept {
    const auto& info = weight::decoder_format(source.format);
    const unsigned bytes = info.bytes_at_rate(source.rate_bits);
    if (info.block_elements == 0U || bytes == 0U) return 0.0;
    return 8.0 * static_cast<double>(bytes) / static_cast<double>(info.block_elements) + source.sidecar_bits;
}

inline constexpr double kBitsPerWeight = bits_per_weight({weight::DecoderFormat::iu4_g64});
static_assert(kBitsPerWeight == 4.25, "IU4 g64: 32 code bytes + one binary16 scale per 64 weights");

struct Row {
    std::string_view lever;     // the engine's profile lever row (receipt key)
    std::string_view on_value;  // the lever value that runs IU4
    Kernel prefill = Kernel::none;
    Kernel decode = Kernel::none;
    Residency residency = Residency::copy;
    Source source{};
    bool prefill_receipt = false;  // a prefill timing receipt shows a win on this source
    bool decode_receipt = false;   // a decode timing receipt shows a win on this source
    std::string_view evidence;     // the receipt, or what a default waits for
};

// Bytes a decode step reads through the IU4 image, per byte of the stored pack. A direct product reads the stored
// codes, so its ratio is 1. 0 when the row has no decode kernel or the source is unsized.
[[nodiscard]] constexpr double decode_read_ratio(const Row& row) noexcept {
    if (row.decode == Kernel::none) return 0.0;
    if (row.residency == Residency::direct) return 1.0;
    const double stored = bits_per_weight(row.source);
    return stored > 0.0 ? kBitsPerWeight / stored : 0.0;
}

// True when the decode image streams fewer bytes than the stored pack.
[[nodiscard]] constexpr bool decode_pays_bytes(const Row& row) noexcept {
    const double ratio = decode_read_ratio(row);
    return ratio > 0.0 && ratio < 1.0;
}

[[nodiscard]] constexpr std::string_view kernel_name(Kernel kernel) noexcept {
    switch (kernel) {
        case Kernel::none: return "none";
        case Kernel::dense_w4a16_rows: return "dense-w4a16-rows";
        case Kernel::grouped_w4a16: return "grouped-w4a16";
        case Kernel::grouped_iu4a4: return "grouped-iu4a4";
        case Kernel::grouped_iu4_direct: return "grouped-iu4-direct";
    }
    return "?";
}

[[nodiscard]] constexpr std::string_view residency_name(Residency residency) noexcept {
    switch (residency) {
        case Residency::copy: return "copy beside the stored pack";
        case Residency::replaces: return "replaces the stored pack";
        case Residency::jit: return "per-prefill layer slots";
        case Residency::direct: return "decoded inside the product";
    }
    return "?";
}

// A profile column selects IU4 by default when its value is the IU4 value and the column is qualified or provisional.
[[nodiscard]] constexpr bool column_selects(const profile::Lever& lever, std::string_view on_value,
                                            profile::Name tier) noexcept {
    const auto column = static_cast<std::size_t>(tier);
    return column < profile::kProfileColumns && lever.value[column] == on_value &&
           (lever.ready[column] || lever.provisional[column]);
}

// The contract defect of one row against the engine's lever table; empty when the row conforms.
[[nodiscard]] constexpr std::string_view audit(const Row& row, std::span<const profile::Lever> table) noexcept {
    // An index, not a pointer compared with null: GCC with -fsanitize=undefined cannot fold that comparison in a
    // constant expression (the static_assert audits of the engine tables).
    std::size_t at = table.size();
    for (std::size_t i = 0; i < table.size(); ++i)
        if (table[i].name == row.lever) at = i;
    if (at == table.size()) return "iu4: the row names no lever of the engine table";
    const profile::Lever& found = table[at];
    const profile::Lever* const lever = &found;
    if (row.on_value.empty() || profile::declared_identity(lever->identity, row.on_value).empty())
        return "iu4: the lever declares no identity for its IU4 value";
    if (lever->builtin == row.on_value || lever->off == row.on_value)
        return "iu4: IU4 is lossy; the builtin and the off value must be the stored format";
    if (lever->kind == profile::Kind::exact) return "iu4: IU4 changes bits; the lever cannot be an exact schedule";
    if (row.prefill == Kernel::none && row.decode == Kernel::none) return "iu4: the row binds no phase";
    if (row.prefill == Kernel::grouped_w4a16 || row.prefill == Kernel::dense_w4a16_rows)
        return "iu4: prefill IU4 runs the integer W4A4 or direct families";
    if (row.decode == Kernel::grouped_iu4a4) return "iu4: decode IU4 runs a W4A16 family";
    if (row.residency == Residency::jit && row.decode != Kernel::none)
        return "iu4: per-prefill slots hold no decode image";
    if (bits_per_weight(row.source) <= 0.0) return "iu4: the decoder table does not size the stored source";
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::quality, profile::Name::turbo}) {
        if (!column_selects(*lever, row.on_value, tier)) continue;
        if (tier == profile::Name::standard) return "iu4: the default column keeps the stored format";
        if (row.decode != Kernel::none && !decode_pays_bytes(row) && !row.decode_receipt)
            return "iu4: a decode default reads at least the stored bytes and has no decode timing receipt";
        if (row.prefill != Kernel::none && !row.prefill_receipt)
            return "iu4: a prefill default has no prefill timing receipt";
    }
    return {};
}

// One effective-config line: what the row runs and the read verdict of its decode phase.
[[nodiscard]] inline std::string describe(const Row& row) {
    const auto fixed = [](double value) {
        char buffer[32];
        const auto result = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::fixed, 2);
        return std::string(buffer, result.ptr);
    };
    std::string line = "iu4 " + std::string(row.lever) + "=" + std::string(row.on_value) + ": prefill " +
                       std::string(kernel_name(row.prefill)) + ", decode " + std::string(kernel_name(row.decode)) + " (" +
                       std::string(residency_name(row.residency)) + "); stored " + fixed(bits_per_weight(row.source)) +
                       " bpw, IU4 " + fixed(kBitsPerWeight) + " bpw";
    if (row.decode == Kernel::none) {
        line += "; decode keeps the stored pack";
    } else {
        line += "; decode reads " + fixed(decode_read_ratio(row)) + "x the stored bytes";
        line += decode_pays_bytes(row) ? " (byte win)"
                : row.decode_receipt   ? " (no byte win; decode timing receipt)"
                                       : " (no byte win; a decode default needs a timing receipt)";
    }
    return line;
}

}  // namespace strix::lowprec::iu4
