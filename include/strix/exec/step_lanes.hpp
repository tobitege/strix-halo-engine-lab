#pragma once

// Multi-request decode steps on the X3 step ABI (strix/exec/descriptor.hpp), for programs captured once
// per program width and replayed for any request set of that width (strix/exec/width_graphs.hpp).
//
// Lane l of a width-W program is StepBlock row l: one query row of its own session (StepRow::slot) at its
// own absolute position (StepRow::position) with its own input id (StepRow::token). Kernels see the rows
// through the backend-neutral lane view (strix/state/lane_view.hpp): strided columns of the device block
// plus the slot directory. Nothing a kernel reads is a host position or a host slot address, so one
// host-to-device copy of the block (1,056 B) per step is the whole per-step input of a replayed program.
//
// Padding: a program of width W serves R <= W requests. Rows [R, W) repeat row 0's slot, position and id
// with every flag clear: they are never picked and every kernel that WRITES session state skips them.

#include "strix/exec/cohort_limits.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/state/lane_view.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::exec {

// 32-bit words between consecutive rows: the stride of a StepRow column.
inline constexpr std::uint32_t kStepRowWords = static_cast<std::uint32_t>(sizeof(StepRow) / sizeof(std::uint32_t));
static_assert(sizeof(StepRow) % sizeof(std::uint32_t) == 0 && (step_valid & state::kLaneWrites) != 0U &&
              step_tape == state::kLaneTape);

// The lane view of a device step block (address arithmetic only: the block is device memory). A row's
// write flag is StepRow::flags & step_valid; make_cohort_step sets it exactly on the requests.
[[nodiscard]] inline state::LaneView step_lane_view(const StepBlock* device_block, const state::SlotEntry* entries,
                                                    std::uint32_t slots, std::uint32_t lanes) {
    const auto* base = reinterpret_cast<const unsigned char*>(device_block) + offsetof(StepBlock, row);
    const auto column = [&](std::size_t field) { return reinterpret_cast<const std::uint32_t*>(base + field); };
    return {column(offsetof(StepRow, position)), column(offsetof(StepRow, slot)), column(offsetof(StepRow, flags)),
            entries, kStepRowWords, slots, lanes};
}

// Width classes of captured cohort programs. A request set of R lanes runs in the smallest class >= R;
// classes are data so a model or device may narrow them (ascending powers of two <= kStepMaskRows).
inline constexpr std::array<std::uint32_t, 5> kCohortWidthClasses{2U, 4U, 8U, 16U, 32U};

[[nodiscard]] constexpr bool valid_width_classes(std::span<const std::uint32_t> classes) noexcept {
    std::uint32_t previous = 0;
    for (const auto width : classes) {
        if (width == 0U || width > kStepMaskRows || (width & (width - 1U)) != 0U || width <= previous) return false;
        previous = width;
    }
    return true;
}

// The class width for `lanes` requests: the smallest class >= lanes that is <= capacity (the rows the
// engine's workspaces hold). 0 = no class fits: run the step without a captured program.
[[nodiscard]] constexpr std::uint32_t cohort_width_class(std::uint32_t lanes, std::uint32_t capacity,
                                                         std::span<const std::uint32_t> classes =
                                                             kCohortWidthClasses) noexcept {
    if (lanes == 0U || !valid_width_classes(classes)) return 0U;
    for (const auto width : classes) {
        if (width >= lanes) return width <= capacity ? width : 0U;
    }
    return 0U;
}

// How a request count maps to a program width. exact: one program per request count (no padded rows: no
// expert, head or attention row work is spent on padding; at most kStepMaskRows captures). classes:
// kCohortWidthClasses with padded rows (fewer programs; padded rows cost row work).
enum class CohortWidths : std::uint8_t { exact, classes };

// 0 = run the step without a program. A lone lane always runs at width 1.
[[nodiscard]] constexpr std::uint32_t cohort_program_width(std::uint32_t lanes, std::uint32_t capacity,
                                                           CohortWidths widths) noexcept {
    if (lanes == 0U || lanes > capacity || lanes > kStepMaskRows) return 0U;
    if (lanes == 1U || widths == CohortWidths::exact) return lanes;
    return cohort_width_class(lanes, capacity);
}

struct CohortLane {
    std::uint32_t slot, position, token;
};

// The step block of one cohort decode step: rows [0, R) are the requests in caller order (valid, sampled
// by the program), rows [R, width) repeat row 0 with every flag clear. Refuses an empty or too wide set, a
// width outside [1, kStepMaxRows], a slot outside the directory, a position at or past `context`, and two
// rows of one slot (each lane writes its own state).
[[nodiscard]] inline StepBlock make_cohort_step(std::span<const CohortLane> lanes, std::uint32_t width,
                                                std::uint32_t slots, std::uint32_t context, std::uint32_t step = 0U) {
    if (lanes.empty() || width == 0U || width > kStepMaxRows || lanes.size() > width)
        throw std::invalid_argument("invalid cohort step width");
    StepBlock block{};
    block.h.rows = width;
    block.h.step = step;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (lane.slot >= slots || lane.position >= context)
            throw std::out_of_range("cohort step lane outside the slot directory or the context");
        for (std::size_t j = 0; j < i; ++j) {
            if (lanes[j].slot == lane.slot) throw std::invalid_argument("two cohort step lanes share a slot");
        }
        block.row[i] = {lane.token, lane.position, lane.slot, kStepNoParent, 0U, step_valid | step_sample, 0U, 0U};
        block.h.valid_mask |= step_mask_bit(i);
    }
    for (std::size_t i = lanes.size(); i < width; ++i) {
        block.row[i] = block.row[0];
        block.row[i].flags = 0U;
    }
    return block;
}

// One slot's causal window inside a mixed cohort step: `rows` consecutive rows at positions position.. of `slot`
// (row 0 = the slot's committed frontier). `tape`: the rows record their convolution inputs (a staged window whose
// partial commit rebuilds the histories by copies, session::RowAppendState).
struct CohortWindow {
    std::uint32_t slot, position, rows;
    bool tape;
};

inline void validate_cohort_windows(std::span<const CohortWindow> windows, std::size_t tokens, std::size_t width,
                                    std::uint32_t slots, std::uint32_t context) {
    if (windows.empty() || tokens > width) throw std::invalid_argument("invalid cohort window geometry");
    std::size_t total = 0;
    for (std::size_t w = 0; w < windows.size(); ++w) {
        const auto& window = windows[w];
        if (window.rows == 0U || window.rows > tokens - total)
            throw std::invalid_argument("invalid cohort window rows");
        if (window.slot >= slots || window.position >= context || window.rows > context - window.position)
            throw std::out_of_range("cohort step window outside the slot directory or the context");
        if (std::ranges::find(windows.first(w), window.slot, &CohortWindow::slot) != windows.first(w).end())
            throw std::invalid_argument("two cohort step windows share a slot");
        total += window.rows;
    }
    if (tokens != total) throw std::invalid_argument("invalid cohort window step rows");
}

// The step block of a mixed cohort step: the windows' rows in caller order (window w's rows consecutive, row i of
// window w at position + i, every row valid and sampled), rows past the windows repeat row 0 with every flag clear.
// The lane kernels read the windows from the rows (state::lane_continues_window): consecutive writing rows of one slot
// at consecutive positions are one causal window. Refuses an empty set, a window of no rows, rows past `width`, a slot
// outside the directory, a window that runs past the context, and two windows of one slot. A set of one-row windows
// is make_cohort_step's block.
[[nodiscard]] inline StepBlock make_cohort_window_step(std::span<const CohortWindow> windows,
                                                       std::span<const std::uint32_t> tokens, std::uint32_t width,
                                                       std::uint32_t slots, std::uint32_t context,
                                                       std::uint32_t step = 0U) {
    if (width > kStepMaxRows) throw std::invalid_argument("invalid cohort window step width");
    validate_cohort_windows(windows, tokens.size(), width, slots, context);
    StepBlock block{};
    block.h.rows = width;
    block.h.step = step;
    std::size_t row = 0;
    for (const auto& window : windows) {
        for (std::uint32_t i = 0; i < window.rows; ++i, ++row) {
            const auto parent = i == 0U ? kStepNoParent : static_cast<std::uint32_t>(row - 1U);
            const auto flags = step_valid | step_sample | (window.tape ? step_tape : 0U);
            block.row[row] = {tokens[row], window.position + i, window.slot, parent, 0U, flags, 0U, 0U};
            block.h.valid_mask |= step_mask_bit(row);
        }
    }
    for (std::size_t i = row; i < width; ++i) {
        block.row[i] = block.row[0];
        block.row[i].parent = kStepNoParent;
        block.row[i].flags = 0U;
    }
    return block;
}

// The table descriptor carries a lease generation and window index per row.
inline constexpr std::uint32_t kCohortTableVersion = 1U;
inline constexpr std::array<std::uint32_t, 12> kCohortTableWidths{
    1U, 2U, 4U, 8U, 16U, 32U, 64U, 96U, 128U, 256U, 512U, kCohortTableMaxRows};

enum class CohortStepClass : std::uint8_t { decode, verify, mixed };
enum class CohortEpilogue : std::uint8_t { picks, scores, sampled };

// The key lists the values a capture may bake in. Slot, position, page map and generation are table data.
struct CohortProgramKey {
    std::uint32_t width = 0;
    CohortStepClass step = CohortStepClass::decode;
    CohortEpilogue epilogue = CohortEpilogue::picks;
    std::uint64_t layout = 0, format = 0, profile = 0, arena_epoch = 0;
    bool capture_output = false;
    std::uint64_t attention_shape = 0;
    bool operator==(const CohortProgramKey&) const = default;
};

struct CohortTableWindow {
    std::uint32_t slot, position, offset, rows;
    std::uint64_t generation;
    CohortEpilogue output;
};

struct CohortTableRow {
    std::uint32_t token, position, slot, flags;
    std::uint32_t window, window_row;
    std::uint64_t generation;
};
static_assert(sizeof(CohortTableRow) == 32U && offsetof(CohortTableRow, generation) == 24U);

[[nodiscard]] inline state::LaneView cohort_table_lane_view(const CohortTableRow* device_rows,
    const state::SlotEntry* entries, std::uint32_t slots, std::uint32_t width) {
    const auto* base = reinterpret_cast<const unsigned char*>(device_rows);
    const auto column = [&](std::size_t field) { return reinterpret_cast<const std::uint32_t*>(base + field); };
    constexpr auto stride = static_cast<std::uint32_t>(sizeof(CohortTableRow) / sizeof(std::uint32_t));
    return {column(offsetof(CohortTableRow, position)), column(offsetof(CohortTableRow, slot)),
            column(offsetof(CohortTableRow, flags)), entries, stride, slots, width};
}

struct CohortTableHeader {
    std::uint32_t version, width, active_rows, windows;
};

struct CohortTableSubmission {
    CohortTableHeader header;
    std::span<const CohortTableRow> rows;
};

// A synchronous decode owner supplies the currently leased slots. There is one
// row per slot and no deferred generation check. Validate before writing any rows.
[[nodiscard]] inline CohortTableSubmission fill_cohort_decode_table(
    std::span<CohortTableRow> table, std::span<const CohortLane> lanes,
    std::uint32_t slots, std::uint32_t context) {
    if (lanes.empty() || lanes.size() > table.size() || table.size() > kCohortTableMaxRows)
        throw std::invalid_argument("invalid cohort decode table width");
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto& lane = lanes[row];
        if (lane.slot >= slots || lane.position >= context)
            throw std::out_of_range("cohort decode lane outside the slot directory or the context");
        if (std::ranges::find(lanes.first(row), lane.slot, &CohortLane::slot) != lanes.first(row).end())
            throw std::invalid_argument("two cohort decode lanes share a slot");
    }
    const auto active = static_cast<std::uint32_t>(lanes.size());
    const auto& first = lanes.front();
    std::ranges::fill(table.subspan(active), CohortTableRow{0U, first.position, first.slot, 0U, 0U, 0U, 0U});
    for (std::uint32_t row = 0; row < active; ++row) {
        const auto& lane = lanes[row];
        table[row] = {lane.token, lane.position, lane.slot, step_valid | step_sample, row, 0U, 0U};
    }
    return {{kCohortTableVersion, static_cast<std::uint32_t>(table.size()), active, active}, table};
}

// Wide table for a synchronous owner staging all windows on one stream. Slot
// leases stay valid through completion, as for fill_cohort_decode_table.
[[nodiscard]] inline CohortTableSubmission fill_cohort_window_table(
    std::span<CohortTableRow> table, std::span<const CohortWindow> windows,
    std::span<const std::uint32_t> tokens, std::uint32_t slots, std::uint32_t context) {
    if (table.size() > kCohortTableMaxRows) throw std::invalid_argument("invalid cohort window table width");
    validate_cohort_windows(windows, tokens.size(), table.size(), slots, context);
    std::size_t row = 0;
    for (std::uint32_t w = 0; w < windows.size(); ++w) {
        const auto& window = windows[w];
        const auto flags = step_valid | step_sample | (window.tape ? step_tape : 0U);
        for (std::uint32_t i = 0; i < window.rows; ++i, ++row)
            table[row] = {tokens[row], window.position + i, window.slot, flags, w, i, 0U};
    }
    const auto& first = windows.front();
    std::ranges::fill(table.subspan(row), CohortTableRow{0U, first.position, first.slot, 0U, 0U, 0U, 0U});
    return {{kCohortTableVersion, static_cast<std::uint32_t>(table.size()), static_cast<std::uint32_t>(row),
             static_cast<std::uint32_t>(windows.size())}, table};
}

[[nodiscard]] constexpr std::uint32_t cohort_table_width(
    std::uint32_t rows, std::uint32_t capacity, CohortWidths strategy,
    std::span<const std::uint32_t> classes = kCohortTableWidths) noexcept {
    if (rows == 0U || rows > capacity || rows > kCohortTableMaxRows) return 0U;
    if (strategy == CohortWidths::exact) return rows;
    std::uint32_t previous = 0U, selected = 0U;
    for (auto width : classes) {
        if (width <= previous || width > kCohortTableMaxRows) return 0U;
        if (selected == 0U && width >= rows && width <= capacity) selected = width;
        previous = width;
    }
    return selected;
}

// The caller owns both storage and publication. A rejected descriptor leaves that storage untouched.
// Each window owns a unique slot and covers an in-order, gap-free subspan of the flattened token IDs.
// A caller may place holes between windows; padding has no state, output, or RNG flags.
[[nodiscard]] inline CohortTableHeader fill_cohort_table(
    std::span<CohortTableRow> table, std::span<const CohortTableWindow> windows,
    std::span<const std::uint32_t> tokens, std::span<const std::uint64_t> generations, std::uint32_t context) {
    if (table.empty() || table.size() > kCohortTableMaxRows || windows.empty() ||
        windows.size() > table.size() || tokens.size() != table.size())
        throw std::invalid_argument("invalid cohort table geometry");
    std::uint32_t previous_end = 0U, active = 0U;
    for (std::size_t w = 0; w < windows.size(); ++w) {
        const auto& window = windows[w];
        if (window.offset < previous_end || window.offset >= table.size() || window.rows == 0U ||
            window.rows > table.size() - window.offset || window.slot >= generations.size() ||
            window.generation == 0U || window.generation != generations[window.slot] ||
            window.position >= context || window.rows > context - window.position ||
            (window.output != CohortEpilogue::picks && window.output != CohortEpilogue::scores &&
             window.output != CohortEpilogue::sampled))
            throw std::invalid_argument("invalid cohort table window");
        for (std::size_t prior = 0; prior < w; ++prior)
            if (windows[prior].slot == window.slot)
                throw std::invalid_argument("two cohort table windows share a slot");
        previous_end = window.offset + window.rows;
        active += window.rows;
    }
    const auto& first = windows.front();
    std::ranges::fill(table, CohortTableRow{tokens[first.offset], first.position, first.slot, 0U, 0U, 0U, first.generation});
    for (std::uint32_t w = 0; w < windows.size(); ++w) {
        const auto& window = windows[w];
        for (std::uint32_t i = 0; i < window.rows; ++i) {
            const auto row = window.offset + i;
            const auto output = window.output == CohortEpilogue::scores ? 0U : step_sample;
            table[row] = {tokens[row], window.position + i, window.slot, step_valid | output, w, i, window.generation};
        }
    }
    return {kCohortTableVersion, static_cast<std::uint32_t>(table.size()), active,
            static_cast<std::uint32_t>(windows.size())};
}

}  // namespace strix::exec
