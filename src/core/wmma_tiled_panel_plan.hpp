#pragma once

#include <cstddef>

namespace strix::core::wmma_panel {
enum class WeightClass { dense_q8, gate_up_q4k, down_q4k, down_q6k };
enum class Width : unsigned { legacy = 0, rows64 = 64, rows128 = 128 };

inline constexpr unsigned kFragmentK = 16;
inline constexpr unsigned kPanelK = 128;
inline constexpr unsigned kSubpanelK = 64;
inline constexpr unsigned kMaxLds = 28 * 1024;
inline constexpr unsigned kMaxVgpr = 64;

// Logical output rows. Gate/up stages both matrices for the same output rows.
template <WeightClass Weight, Width PanelWidth>
struct Tile {
    static_assert(PanelWidth == Width::rows64 || PanelWidth == Width::rows128);
    static constexpr unsigned outputs = static_cast<unsigned>(PanelWidth);
    static constexpr bool dense = Weight == WeightClass::dense_q8;
    static constexpr unsigned columns = outputs * (Weight == WeightClass::gate_up_q4k ? 2U : 1U);
    static constexpr unsigned column_tiles = columns / 16U;
    static constexpr unsigned waves = dense ? 8U : columns / 16U;
    static constexpr unsigned threads = waves * 32U;
    static constexpr unsigned dense_wave_tiles = 2U;
    static constexpr unsigned rows = dense ? 16U * waves / (column_tiles / dense_wave_tiles) : 32U;
    static constexpr unsigned staged_k = dense ? (outputs == 64U ? kPanelK : kSubpanelK) : kSubpanelK / 2U;
    static constexpr unsigned pitch = staged_k + 8U;
    // The grouped row table holds the original row, slot and scale exponent.
    static constexpr unsigned lds_bytes = 2U * (columns + (dense ? 0U : rows)) * pitch + (dense ? 0U : 12U * rows);
    static_assert(lds_bytes <= kMaxLds);
};

struct Resources {
    unsigned lds_bytes = 0;
    unsigned vgprs = 0;
    unsigned scratch_bytes = 0;
    unsigned resident_blocks = 0;
};

constexpr bool admits(const Resources& r, unsigned waves) {
    return r.lds_bytes != 0U && r.lds_bytes <= kMaxLds &&
           r.vgprs != 0U && r.vgprs <= kMaxVgpr && r.scratch_bytes == 0U &&
           r.resident_blocks >= 2U && r.resident_blocks * waves >= 8U;
}

template <WeightClass Weight>
constexpr bool supported(unsigned outputs, unsigned k, unsigned rows) {
    using Small = Tile<Weight, Width::rows64>;
    return outputs != 0U && outputs % Small::outputs == 0U &&
           k != 0U && k % kPanelK == 0U && rows >= Small::rows;
}

// Admission is per weight class and kernel entry point. A wider panel must
// retain at least the resident wave count of the viable smaller panel.
template <WeightClass Weight>
constexpr Width select_panel(Width requested, unsigned outputs, unsigned k, unsigned rows,
                             const Resources& small, const Resources& wide) {
    using Small = Tile<Weight, Width::rows64>;
    using Wide = Tile<Weight, Width::rows128>;
    if (requested == Width::legacy || !supported<Weight>(outputs, k, rows))
        return Width::legacy;
    const bool small_ok = admits(small, Small::waves);
    if (requested == Width::rows128 && outputs % Wide::outputs == 0U &&
        admits(wide, Wide::waves) &&
        (!small_ok || wide.resident_blocks * Wide::waves >= small.resident_blocks * Small::waves))
        return Width::rows128;
    return small_ok ? Width::rows64 : Width::legacy;
}
}  // namespace strix::core::wmma_panel
