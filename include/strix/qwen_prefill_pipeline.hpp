#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::qwen_pp {
// Wire v2 rows: BF16 HC streams, BF16 attention input (HC output), one FP32 coefficient per stream.
// A folded next-layer HC is already executed: its output must travel with its skip marker.
// The row is sized by the model contract (hidden width, HC streams); Flash Next is 2560 x 4 = 25,616 B.
struct SeamGeometry {
    std::uint32_t hidden = 2560U;
    std::uint32_t hc_count = 4U;
    static constexpr SeamGeometry flash_next() noexcept { return {}; }
    // Refuses a width the wire cannot carry (BF16 rows of whole 16-byte pieces) and any stream count but the
    // four-stream HC wire the seam pack/unpack kernels are written for.
    static SeamGeometry of(std::uint64_t hidden, std::uint64_t hc_count) {
        if (hidden == 0U || hidden > 65536U || hidden % 8U != 0U || hc_count != 4U)
            throw std::invalid_argument("pair seam requires hidden %8 in 8..65536 and four HC streams");
        return {static_cast<std::uint32_t>(hidden), static_cast<std::uint32_t>(hc_count)};
    }
    constexpr std::size_t hc_bytes() const noexcept { return std::size_t{hc_count} * hidden * sizeof(std::uint16_t); }
    constexpr std::size_t attention_bytes() const noexcept { return std::size_t{hidden} * sizeof(std::uint16_t); }
    constexpr std::size_t coefficient_bytes() const noexcept { return std::size_t{hc_count} * sizeof(float); }
    constexpr std::size_t row_bytes() const noexcept { return hc_bytes() + attention_bytes() + coefficient_bytes(); }
    constexpr bool operator==(const SeamGeometry&) const noexcept = default;
};
struct Seam {
    static constexpr std::uint64_t magic = 0x5050325345414d02ULL;
    SeamGeometry geometry;
    std::vector<std::byte> bytes;
    explicit Seam(std::uint32_t rows, SeamGeometry seam_geometry = SeamGeometry::flash_next())
        : geometry(seam_geometry), bytes(static_cast<std::size_t>(rows) * seam_geometry.row_bytes()) {}
    std::byte* row(std::uint32_t index) { return bytes.data() + static_cast<std::size_t>(index) * geometry.row_bytes(); }
};
static_assert(SeamGeometry::flash_next().row_bytes() == 25616U);
static_assert(SeamGeometry{2048U, 4U}.row_bytes() == 20496U); // Qwen4-35B-A3B
// Pair geometry: the decoder layer count (stage cuts, state hand-off terminal slot) and the seam row.
inline constexpr std::uint32_t max_pair_layers = 64U;
struct PairGeometry {
    std::uint32_t layers = 48U;
    SeamGeometry seam;
    static constexpr PairGeometry flash_next() noexcept { return {}; }
    static PairGeometry of(std::uint64_t layers, std::uint64_t hidden, std::uint64_t hc_count) {
        if (layers < 2U || layers > max_pair_layers)
            throw std::invalid_argument("pair prefill requires 2.." + std::to_string(max_pair_layers) + " decoder layers");
        return {static_cast<std::uint32_t>(layers), SeamGeometry::of(hidden, hc_count)};
    }
    constexpr bool operator==(const PairGeometry&) const noexcept = default;
};
static_assert(sizeof(float) == 4U);

// Layers [begin, end) of one stage. A half end ("0:22.5") also runs the attention sub-block of layer `end`;
// a half begin ("22.5:48" on 48 layers) starts at the feed-forward half of layer `begin`.
struct LayerRange {
    std::uint32_t begin = 0;
    std::uint32_t end = 48;
    bool enabled = false;
    bool begin_half = false;
    bool end_half = false;
};
inline LayerRange parse_range(const char* value, std::uint32_t layers) {
    if (!value) return {0, layers, false};
    const std::string_view text(value);
    const auto colon = text.find(':');
    LayerRange range{0, 0, true};
    if (colon == std::string_view::npos || colon == 0 || colon + 1U == text.size())
        throw std::invalid_argument("STRIX_QWEN_PF_LAYER_RANGE requires begin:end");
    const auto half = [](std::string_view& part) {
        if (!part.ends_with(".5")) return false;
        part.remove_suffix(2U);
        return true;
    };
    auto begin_text = text.substr(0, colon), end_text = text.substr(colon + 1U);
    range.begin_half = half(begin_text);
    range.end_half = half(end_text);
    const auto first = std::from_chars(begin_text.data(), begin_text.data() + begin_text.size(), range.begin);
    const auto last = std::from_chars(end_text.data(), end_text.data() + end_text.size(), range.end);
    if (first.ec != std::errc{} || first.ptr != begin_text.data() + begin_text.size() || last.ec != std::errc{} ||
        last.ptr != end_text.data() + end_text.size() || (range.begin_half && range.begin == 0U) ||
        2ULL * range.begin + (range.begin_half ? 1U : 0U) >= 2ULL * range.end + (range.end_half ? 1U : 0U) ||
        range.end + (range.end_half ? 1U : 0U) > layers)
        throw std::invalid_argument("STRIX_QWEN_PF_LAYER_RANGE is outside the model");
    return range;
}
// Interleaved virtual stages (PR-3, option C): the running (stage, chunk) step and its layers, set by the driver
// around each cursor advance. Inactive: the process range (STRIX_QWEN_PF_LAYER_RANGE, the two-stage pair path).
struct PipeStep {
    bool active = false;
    std::uint32_t stage = 0;
    std::uint32_t stages = 0;
    std::uint64_t chunk = 0;
    LayerRange range;
};
inline PipeStep pipe_step;
inline LayerRange step_or_process_range(const char* process_text, std::uint32_t layers) {
    return pipe_step.active ? pipe_step.range : parse_range(process_text, layers);
}
} // namespace strix::qwen_pp
