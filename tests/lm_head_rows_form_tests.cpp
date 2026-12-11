// Rows LM head form plan (strix/lm_head_rows_form.hpp): cohort pieces whose staged input copy does not fit the
// shared-memory budget run as staged lean window pieces (measured 5.10 vs 8.13 ms unstaged, k-cohgraph t1); staged
// pieces, windows, non-Q8 heads, explicit wide sites, unfit window pieces and the rollback keep the incumbent forms.
#include "strix/lm_head_rows_form.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
constexpr std::uint64_t kLds = 48U * 1024U;
strix::LmHeadRowsForm form(std::uint32_t rows, std::uint32_t hidden) {
    strix::LmHeadRowsFormQuery q;
    q.rows = rows; q.hidden = hidden; q.lds_limit = kLds;
    return strix::lm_head_rows_form(q);
}
// The form selection before window_quarters existed: with the one-pass lever off every query must still give it.
constexpr strix::LmHeadRowsForm incumbent_form(const strix::LmHeadRowsFormQuery& q) {
    using strix::LmHeadRowsForm;
    if (q.rows > 4U && strix::lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.lds_limit) return LmHeadRowsForm::staged;
    if (q.window_pieces_enabled && !q.wide_override && q.q8 && q.rows > q.window_rows && q.rows <= q.cohort_piece_rows &&
        q.hidden != 0U && q.hidden % 256U == 0U && strix::lm_head_rows_staged_bytes(q.window_rows, q.hidden) <= q.lds_limit) {
        if (q.halves_enabled && q.rows == 2U * q.window_rows &&
            strix::lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.device_lds)
            return LmHeadRowsForm::window_halves;
        return LmHeadRowsForm::window_pieces;
    }
    return LmHeadRowsForm::unstaged;
}

// Host model of the window_quarters kernel schedule (lean_q8_lm_head_rows_kernel, Halves = 4): blocks of
// `block_logits` vocabulary rows, groups of 8 waves x cols logits, per group the windows in order with one restage per
// pair of windows. Every (live row, vocabulary row) must be stored exactly once, from the staged copy of its own input
// row, and every wave of a block must meet the same barriers.
bool quarters_schedule_covers(std::uint32_t live, std::uint32_t vocab, std::uint32_t cols) {
    constexpr std::uint32_t window = 8U, windows = strix::lm_head_one_pass_windows, waves = 8U, block_logits = 256U;
    const std::uint32_t groups = block_logits / (waves * cols), blocks = (vocab + block_logits - 1U) / block_logits;
    std::vector<std::uint32_t> stored(static_cast<std::size_t>(live) * vocab, 0U);
    for (std::uint32_t block = 0; block < blocks; ++block) {
        std::vector<std::uint32_t> barriers(waves, 0U);
        for (std::uint32_t wave = 0; wave < waves; ++wave) {
            std::vector<std::uint32_t> staged_rows;  // input row held by each staged slot
            for (std::uint32_t group = 0; group < groups; ++group) {
                if ((block * groups + group) * waves * cols >= vocab) break;
                const auto first = ((block * groups + group) * waves + wave) * cols;
                for (std::uint32_t half = 0; half < windows; ++half) {
                    const auto row0 = half * window;
                    if (row0 >= live) break;
                    if (half % 2U == 0U) {
                        barriers[wave] += group != 0U || half != 0U ? 2U : 1U;
                        staged_rows.assign(2U * window, 0U);
                        // Entries past the live rows repeat the last live row (the launcher pads the views).
                        for (std::uint32_t i = 0; i < 2U * window; ++i) staged_rows[i] = std::min(row0 + i, live - 1U);
                    }
                    if (first >= vocab) continue;
                    const auto staged_row0 = row0 % (2U * window);
                    for (std::uint32_t slot = 0; slot < window * cols; ++slot) {
                        const auto row = first + slot / window, r = slot % window;
                        if (row >= vocab || row0 + r >= live) continue;
                        if (staged_rows[staged_row0 + r] != row0 + r) return false;
                        ++stored[static_cast<std::size_t>(row0 + r) * vocab + row];
                    }
                }
            }
        }
        for (std::uint32_t wave = 1; wave < waves; ++wave)
            if (barriers[wave] != barriers[0]) return false;
    }
    return std::all_of(stored.begin(), stored.end(), [](std::uint32_t n) { return n == 1U; });
}
}  // namespace

int main() {
    using F = strix::LmHeadRowsForm;
    // Qwen4 head (hidden 2048): a C8 cohort piece of 16 rows needs 64 KiB staged -> window pieces (was unstaged).
    expect(strix::lm_head_rows_staged_bytes(16U, 2048U) == 64U * 1024U, "staged bytes of 16 x 2048 BF16 rows");
    expect(form(16U, 2048U) == F::window_pieces, "16-row cohort piece at hidden 2048 runs as window pieces");
    for (std::uint32_t rows = 13U; rows <= 16U; ++rows)
        expect(form(rows, 2048U) == F::window_pieces, "13..16-row pieces at hidden 2048 do not fit: window pieces");
    for (std::uint32_t rows = 5U; rows <= 12U; ++rows)
        expect(form(rows, 2048U) == F::staged, "pieces whose copy fits stay staged");
    for (std::uint32_t rows = 1U; rows <= 4U; ++rows)
        expect(form(rows, 2048U) == F::unstaged, "up to four rows keep the unstaged rows body");
    expect(form(16U, 3072U) == F::window_pieces, "hidden 3072: an 8-row window piece fits 48 KiB exactly");
    expect(form(16U, 4096U) == F::unstaged, "hidden 4096: an 8-row window piece needs 64 KiB and keeps unstaged");
    // Windows (<= 8 rows) that cannot stage, and cohort pieces whose window pieces cannot stage either, keep unstaged.
    expect(form(8U, 5120U) == F::unstaged, "an 8-row window at hidden 5120 keeps the unstaged form");
    expect(form(10U, 5120U) == F::unstaged, "a cohort piece whose window pieces do not fit keeps the unstaged form");
    expect(form(16U, 2050U) == F::unstaged, "hidden not a multiple of 256 keeps the unstaged form");
    expect(form(17U, 2048U) == F::unstaged, "more rows than one cohort piece keep the unstaged form");
    strix::LmHeadRowsFormQuery q;
    q.rows = 16U; q.hidden = 2048U; q.lds_limit = kLds;
    q.q8 = false;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "Q6P / IU4 heads keep the unstaged form");
    q.q8 = true; q.wide_override = true;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "an explicit wide-rows site keeps its form");
    q.wide_override = false; q.window_pieces_enabled = false;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "rollback restores the incumbent unstaged form");
    q.window_pieces_enabled = true; q.lds_limit = 64U * 1024U;
    expect(strix::lm_head_rows_form(q) == F::staged, "a larger shared-memory budget stages the piece");
    expect(strix::lm_head_cohort_piece_rows(false) == 16U, "cohort head pieces of 16 rows without a low-bit head copy");
    expect(strix::lm_head_cohort_piece_rows(true) == 8U, "a low-bit head copy keeps cohort pieces at one window");
    // window_halves: a piece of exactly two windows whose staged copy fits the device's per-block shared memory
    // runs as one launch (head read once); opt-in, and every other piece keeps its form.
    const auto halves = [](std::uint32_t rows, std::uint32_t hidden, std::uint64_t device, bool on) {
        strix::LmHeadRowsFormQuery h;
        h.rows = rows; h.hidden = hidden; h.lds_limit = kLds; h.device_lds = device; h.halves_enabled = on;
        return strix::lm_head_rows_form(h);
    };
    constexpr std::uint64_t kDevice = 64U * 1024U;
    expect(halves(16U, 2048U, kDevice, true) == F::window_halves, "16 rows at hidden 2048 fit 64 KiB: window halves");
    expect(halves(16U, 2048U, kDevice, false) == F::window_pieces, "halves off (default) keeps window pieces");
    expect(halves(16U, 2048U, 0U, true) == F::window_pieces, "unknown device shared memory keeps window pieces");
    expect(halves(16U, 2048U, kDevice - 1U, true) == F::window_pieces, "a copy that does not fit keeps window pieces");
    expect(halves(16U, 3072U, kDevice, true) == F::window_pieces, "hidden 3072 (96 KiB) keeps window pieces");
    for (std::uint32_t rows = 13U; rows <= 15U; ++rows)
        expect(halves(rows, 2048U, kDevice, true) == F::window_pieces, "pieces other than two full windows keep pieces");
    for (std::uint32_t rows = 5U; rows <= 12U; ++rows)
        expect(halves(rows, 2048U, kDevice, true) == F::staged, "staged pieces keep the staged form with halves on");
    expect(halves(8U, 5120U, kDevice, true) == F::unstaged, "windows keep their forms with halves on");
    strix::LmHeadRowsFormQuery w;
    w.rows = 16U; w.hidden = 2048U; w.lds_limit = kLds; w.device_lds = kDevice; w.halves_enabled = true; w.q8 = false;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "non-Q8 heads keep the unstaged form with halves on");
    w.q8 = true; w.wide_override = true;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "an explicit wide-rows site keeps its form with halves on");
    w.wide_override = false; w.window_pieces_enabled = false;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "the window-pieces rollback also turns window halves off");
    // window_quarters (one-pass lever, default off). Off: every query keeps the incumbent form and piece.
    constexpr std::uint32_t hiddens[] = {256U, 512U, 1024U, 2048U, 2050U, 3072U, 4096U, 5120U};
    constexpr std::uint64_t devices[] = {0U, 64U * 1024U, 128U * 1024U};
    for (const auto hidden : hiddens)
        for (const auto device : devices)
            for (unsigned flags = 0; flags < 32U; ++flags)
                for (std::uint32_t rows = 1U; rows <= 128U; ++rows) {
                    strix::LmHeadRowsFormQuery o;
                    o.rows = rows; o.hidden = hidden; o.lds_limit = (flags & 16U) ? 64U * 1024U : kLds; o.device_lds = device;
                    o.q8 = (flags & 1U) != 0U; o.wide_override = (flags & 2U) != 0U;
                    o.window_pieces_enabled = (flags & 4U) != 0U; o.halves_enabled = (flags & 8U) != 0U;
                    expect(strix::lm_head_rows_form(o) == incumbent_form(o), "one-pass off keeps every incumbent form");
                    for (const bool low_bit : {false, true})
                        expect(strix::lm_head_next_piece_rows(o, low_bit) == std::min(rows, strix::lm_head_cohort_piece_rows(low_bit)),
                            "one-pass off keeps the incumbent piece rows");
                    o.one_pass_enabled = true;
                    const auto on = strix::lm_head_rows_form(o);
                    expect(on == incumbent_form(o) || (on == F::window_quarters && rows > 16U && rows <= 32U &&
                        incumbent_form(o) == F::unstaged), "one-pass on only replaces 17..32-row pieces that had no form");
                }
    const auto one_pass = [](std::uint32_t rows, std::uint32_t hidden, std::uint64_t device) {
        strix::LmHeadRowsFormQuery o;
        o.rows = rows; o.hidden = hidden; o.lds_limit = kLds; o.device_lds = device; o.halves_enabled = true;
        o.one_pass_enabled = true;
        return o;
    };
    for (std::uint32_t rows = 17U; rows <= 32U; ++rows)
        expect(strix::lm_head_rows_form(one_pass(rows, 2048U, kDevice)) == F::window_quarters,
            "17..32 rows at hidden 2048 run as one window_quarters launch");
    expect(strix::lm_head_rows_form(one_pass(16U, 2048U, kDevice)) == F::window_halves, "16 rows keep window halves");
    expect(strix::lm_head_rows_form(one_pass(33U, 2048U, kDevice)) == F::unstaged, "more than four windows are not one piece");
    expect(strix::lm_head_rows_form(one_pass(32U, 2048U, kDevice - 1U)) == F::unstaged, "a pair of windows must fit the block");
    expect(strix::lm_head_rows_form(one_pass(32U, 2048U, 0U)) == F::unstaged, "unknown device shared memory: no quarters");
    expect(strix::lm_head_rows_form(one_pass(32U, 1024U, kDevice)) != F::window_quarters,
        "where a 16-row piece stages the pieces keep their staged form");
    expect(strix::lm_head_rows_form(one_pass(32U, 4096U, 2U * kDevice)) != F::window_quarters,
        "a window that cannot stage within the budget keeps its form");
    // The piece sequence of a cohort covers its rows; one-pass pieces are followed by incumbent pieces.
    for (std::uint32_t total = 9U; total <= 128U; ++total)
        for (const bool low_bit : {false, true}) {
            std::uint32_t done = 0U, quarters = 0U;
            while (done < total) {
                auto piece = one_pass(total - done, 2048U, kDevice);
                piece.one_pass_enabled = !low_bit;
                const auto n = strix::lm_head_next_piece_rows(piece, low_bit);
                expect(n >= 1U && n <= total - done, "a piece takes at least one and at most the remaining rows");
                if (n == 0U) break;
                piece.rows = n;
                const auto f = strix::lm_head_rows_form(piece);
                if (f == F::window_quarters) ++quarters;
                expect(low_bit ? n <= 8U && f != F::window_quarters : (n > 16U) == (f == F::window_quarters),
                    "pieces above 16 rows are window_quarters; a low-bit head copy keeps one-window pieces");
                done += n;
            }
            expect(done == total, "the pieces cover the cohort rows");
            expect(low_bit ? quarters == 0U : quarters == total / 32U + (total % 32U > 16U ? 1U : 0U),
                "one window_quarters piece per 32 rows and for a tail above 16 rows");
        }
    // Head reads per cohort head (one per launch) at the odd row counts of the device bench: one window_quarters
    // launch covers at most 32 rows (four 8-row windows), so 33..64 rows read the head twice; the A8 WMMA head reads it
    // once per 64 rows. 33 = 32 + 1, 49 = 32 + 17 and 63 = 32 + 31 split as such.
    struct HeadReads { std::uint32_t rows, one_pass, a8; std::uint32_t first, second; };
    for (const auto& c : {HeadReads{17U, 1U, 1U, 17U, 0U}, HeadReads{20U, 1U, 1U, 20U, 0U}, HeadReads{25U, 1U, 1U, 25U, 0U},
             HeadReads{31U, 1U, 1U, 31U, 0U}, HeadReads{32U, 1U, 1U, 32U, 0U}, HeadReads{33U, 2U, 1U, 32U, 1U},
             HeadReads{49U, 2U, 1U, 32U, 17U}, HeadReads{63U, 2U, 1U, 32U, 31U}, HeadReads{64U, 2U, 1U, 32U, 32U}}) {
        std::uint32_t done = 0U, launches = 0U, pieces[2] = {0U, 0U};
        while (done < c.rows) {
            const auto n = strix::lm_head_next_piece_rows(one_pass(c.rows - done, 2048U, kDevice), false);
            if (n == 0U) break;
            if (launches < 2U) pieces[launches] = n;
            ++launches;
            done += n;
        }
        expect(done == c.rows && launches == c.one_pass && pieces[0] == c.first && pieces[1] == c.second,
            "one-pass head: 17..32 rows in one launch, 33..64 rows in two (32 + the rest)");
        expect((c.rows + strix::lm_head_cohort_a8_launch_rows - 1U) / strix::lm_head_cohort_a8_launch_rows == c.a8,
            "A8 WMMA head: one launch per 64 rows");
    }
    for (std::uint32_t live = 17U; live <= 32U; ++live)
        for (const std::uint32_t cols : {1U, 2U})
            for (const std::uint32_t vocab : {1U, 15U, 16U, 255U, 256U, 257U, 1000U})
                expect(quarters_schedule_covers(live, vocab, cols),
                    "window_quarters stores every (row, vocabulary row) once from its own staged row, barriers uniform");
    // A8 WMMA cohort head: FAST / TURBO signal and lever both needed, 17..128 rows, never with a low-bit head copy.
    for (std::uint32_t rows = 1U; rows <= 160U; ++rows) {
        const bool in_range = rows >= 17U && rows <= 128U;
        expect(strix::lm_head_cohort_a8_wmma_admitted(rows, 2048U, true, true, false, true) == in_range,
            "A8 WMMA cohort head admits 17..128 rows");
        expect(!strix::lm_head_cohort_a8_wmma_admitted(rows, 2048U, false, true, false, true) &&
            !strix::lm_head_cohort_a8_wmma_admitted(rows, 2048U, true, false, false, true) &&
            !strix::lm_head_cohort_a8_wmma_admitted(rows, 2048U, true, true, true, true) &&
            !strix::lm_head_cohort_a8_wmma_admitted(rows, 2048U, true, true, false, false),
            "lever off, EXACT, a low-bit head copy or unaligned weights keep the incumbent head");
    }
    expect(!strix::lm_head_cohort_a8_wmma_admitted(32U, 2080U, true, true, false, true) &&
        !strix::lm_head_cohort_a8_wmma_admitted(32U, 0U, true, true, false, true) &&
        !strix::lm_head_cohort_a8_wmma_admitted(32U, 8256U, true, true, false, true) &&
        strix::lm_head_cohort_a8_wmma_admitted(32U, 8192U, true, true, false, true),
        "A8 WMMA cohort head needs whole 64-feature block pairs up to 8192 features");
    for (std::uint32_t rows = 1U; rows <= 64U; ++rows) {
        const auto tile = strix::lm_head_cohort_a8_tile_rows(rows);
        expect(tile >= rows && tile < rows + 16U && tile % 16U == 0U && tile <= 64U, "A8 tile rows: next multiple of 16");
    }
    if (failures) return EXIT_FAILURE;
    std::puts("PASS: lm head rows form (staged fits, cohort window pieces/halves, windows/non-Q8/wide/rollback unchanged)");
    return EXIT_SUCCESS;
}
