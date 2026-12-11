#pragma once

#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/slot_windows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// Pass plan of one cohort decode step: `lanes` decode lanes run as `count` batched passes of at most `cap` rows.
//
// A backend binds this when its batched forward keeps a row's arithmetic only up to a row cap (for example a dense
// rows family whose one-row body holds up to a fixed row count and switches to a tile GEMM above it). Running the
// cohort in passes of at most `cap` rows then gives every lane the bits it has at any cohort width up to the cap.
//
// Balanced: the first `extra` passes take base + 1 rows and the others base rows, so passes are contiguous lane
// ranges in order, larger passes come first, and with a cap of at least 3 a cohort above the cap never leaves a pass
// of one row (17 -> 9 + 8, 24 -> 12 + 12, 32 -> 16 + 16, 33 -> 11 + 11 + 11, 34 -> 12 + 11 + 11 at cap 16).
// A cap of 0 or a cap of at least `lanes` is one pass of every lane.
//
// Pure host arithmetic: no device types. The backend supplies the cap; the engine runs one append per pass.
namespace strix::serve {

// Retained rows are already ordered by their hidden-image offsets. Otherwise
// partition whole accepted windows by replay width, in their commit order.
template <class Keep, class Single, class Run>
void for_each_keep_pass(std::span<const Keep> keeps, bool batch, std::uint32_t target_rows,
                        std::uint32_t replay_rows, Single&& one, Run&& run) {
    while (!keeps.empty()) {
        auto pass = keeps;
        if (const auto pass_end = keeps.front().retained_pass_end; pass_end != 0U) {
            const auto end = std::ranges::find_if(keeps, [pass_end](const auto& k) { return k.row0 >= pass_end; });
            pass = keeps.first(static_cast<std::size_t>(end - keeps.begin()));
            if (pass.empty()) throw std::logic_error("kept rows start outside the retained pass");
        }
        if (!batch && pass.front().retained_pass_end == 0U) {
            for (const auto& keep : pass) one(keep);
        } else if (!batch || target_rows <= replay_rows) {
            run(pass);
        } else {
            std::vector<session::SlotRows> windows;
            windows.reserve(pass.size());
            for (const auto& keep : pass) windows.push_back({keep.slot, keep.keep});
            for_each_slot_pass(windows, replay_rows, [&](std::size_t first, std::size_t count, std::size_t, std::size_t) {
                run(pass.subspan(first, count));
            });
        }
        keeps = keeps.subspan(pass.size());
    }
}

// Fixed scratch tiles retain their original row order and keep the short final tile.
template <class Run>
void for_each_row_tile(unsigned rows, unsigned tile_rows, Run&& run) {
    if (tile_rows == 0U) throw std::invalid_argument("row tile capacity must be positive");
    for (unsigned first = 0; first < rows;) {
        const auto count = std::min(tile_rows, rows - first);
        run(first, count);
        first += count;
    }
}

// Wide verify keeps each speculative window intact. The binding supplies the
// window descriptor type and its flags for the shared row partition.
template <class Spec, class Run>
void for_each_row_tile(unsigned rows, unsigned tile_rows, const Spec* spec, Run&& run) {
    if (rows <= tile_rows) {
        run(0U, rows, spec);
    } else if (spec) {
        for (unsigned i = 0; i < spec->nseg; ++i) {
            const auto& segment = spec->seg[i];
            const Spec window{segment.slot, segment.n_rep, segment.cur, spec->row_flag + segment.row0,
                              spec->replay_flag};
            run(segment.row0, segment.n, &window);
        }
    } else {
        for_each_row_tile(rows, tile_rows, [&](unsigned first, unsigned count) { run(first, count, spec); });
    }
}

struct CohortPasses {
    unsigned count = 0U;
    unsigned base = 0U;
    unsigned extra = 0U;
    [[nodiscard]] constexpr unsigned rows(unsigned pass) const noexcept { return base + (pass < extra ? 1U : 0U); }
    [[nodiscard]] constexpr unsigned first(unsigned pass) const noexcept {
        return pass * base + (pass < extra ? pass : extra);
    }
};

[[nodiscard]] constexpr CohortPasses plan_cohort_passes(unsigned lanes, unsigned cap) noexcept {
    if (lanes == 0U) return {};
    if (cap == 0U || cap >= lanes) return {1U, lanes, 0U};
    const unsigned count = lanes / cap + (lanes % cap != 0U ? 1U : 0U);
    return {count, lanes / count, lanes % count};
}

// A physical forward can share some kernels within a chunk and others across
// all chunks. Validate the partition before any pass mutates a lane. Chunk
// sizes count lane windows; a lane window always stays in one pass.
struct CohortChunkPass {
    std::size_t first_chunk = 0, chunks = 0;
    std::size_t first_member = 0, members = 0;
};

struct CohortRowPrefix {
    std::size_t physical = 0, active = 0;
};

struct CohortRowIndex {
    std::size_t member = 0, row = 0;
};

struct CohortRowOrder {
    std::vector<CohortRowIndex> rows;
    std::size_t active = 0;
};

// Order the real prefixes before the padding for a kernel with one active
// prefix. Preserve the (member, row) destination for every physical row.
[[nodiscard]] CohortRowOrder plan_cohort_row_order(std::span<const CohortRowPrefix> windows);

[[nodiscard]] std::vector<CohortChunkPass> plan_cohort_chunk_passes(
    std::span<const std::size_t> chunk_sizes, std::span<const std::size_t> chunks_per_pass,
    std::size_t member_count);

// Tile the operators inside one forward. Keep whole chunks and their leased primary in one tile.
[[nodiscard]] std::vector<CohortChunkPass> plan_cohort_operator_tiles(
    std::span<const std::size_t> chunk_sizes, std::span<const std::uint32_t> chunk_rows,
    std::size_t member_count, std::uint32_t row_cap);

// One cohort decode step through its passes, the transaction every pass-splitting engine runs: the input ids are copied
// into `snapshot` for split passes (ids and top may overlap), `run_pass(first, rows, pass_ids, pass_picks)` writes
// each pass's picks into `picks`, and `top` receives the picks only after the last pass finished. A pass that throws
// calls `retire()` (the engine retires every lane of the cohort, as one batched forward would) and rethrows with `top`
// untouched.
template <class RunPass, class Retire>
void run_cohort_passes(std::span<const unsigned> ids, std::span<unsigned> top, unsigned cap,
                       std::vector<unsigned>& snapshot, std::vector<unsigned>& picks, RunPass&& run_pass,
                       Retire&& retire) {
    if (ids.size() > top.size() || ids.size() > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("cohort pass input and output sizes differ or exceed capacity");
    const auto passes = plan_cohort_passes(static_cast<unsigned>(ids.size()), cap);
    picks.assign(ids.size(), 0U);
    if (passes.count > 1U) snapshot.assign(ids.begin(), ids.end());
    try {
        if (passes.count == 1U) {
            run_pass(0U, passes.base, ids, std::span<unsigned>(picks));
        } else {
            for (unsigned pass = 0; pass < passes.count; ++pass) {
                const auto first = passes.first(pass);
                const auto rows = passes.rows(pass);
                run_pass(first, rows, std::span<const unsigned>(snapshot).subspan(first, rows),
                         std::span<unsigned>(picks).subspan(first, rows));
            }
        }
    } catch (...) {
        retire();
        throw;
    }
    std::copy(picks.begin(), picks.end(), top.begin());
}

}  // namespace strix::serve
