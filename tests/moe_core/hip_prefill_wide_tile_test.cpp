// Host test of the TURBO prefill wide tile (moe_core/hip_prefill_wide_tile.hpp, STRIX_HIP_PREFILL_MOE_WIDE):
//  1. selection: only prefill passes of >= 256 rows whose FP16 candidate is a pretile M64/M128 descriptor move to
//     pretile_m128; switch off, decode passes, short and M32 candidates keep their schedule;
//  2. geometry equals the unified K32 CTA design: M128 x K32, 8 waves, N128 4x2
//     waves (20,480 B LDS) for gate/up, N256 2x4 waves (30,720 B) for down, 40-half row stride;
//  3. fragment skip: per wave, the live M16 fragments of a descriptor equal the reference frag_mask population for
//     the 128-row pair and the 64-row tail descriptors (and every partial count in between);
//  4. load and decode maps cover each (row, K8 vector) and each (column, K16) of a K32 stage exactly once.
#include "moe_core/hip_prefill_wide_tile.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace gm = strix::moe_core::grouped_microscaled;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

template<unsigned Columns, unsigned RowWaves, unsigned Lds>
void check_layout() {
    using L = gm::WideM128Layout<Columns>;
    check(L::kRows == 128U && L::kStageK == 32U && L::kThreads == 256U, "m128 k32 256 threads");
    check(L::kRowWaves == RowWaves && L::kColumnWaves == 8U / RowWaves, "wave grid");
    check(L::kLdsBytes == Lds, "lds bytes equal the reference");
    check(L::kRowVectors * 8U == 40U, "40-half row stride");
    std::vector<unsigned> a(L::kRows * L::kStageVectors, 0U), b(Columns * 2U, 0U);
    for (unsigned t = 0U; t < L::kThreads; ++t) {
        for (unsigned i = 0U; i < L::kLoads; ++i) ++a[L::load_row(t, i) * L::kStageVectors + L::load_vector(t, i)];
        for (unsigned i = 0U; i < L::kDecodes; ++i) ++b[L::decode_column(t, i) * 2U + L::decode_k16(t, i)];
    }
    for (unsigned v : a) check(v == 1U, "A stage covered once");
    for (unsigned v : b) check(v == 1U, "B stage covered once");
    // Reference frag_mask: fragment im of wave wm is live when any of its 16 rows is < active rows.
    for (unsigned rows = 1U; rows <= 128U; ++rows)
        for (unsigned wave = 0U; wave < 8U; ++wave) {
            unsigned ref = 0U;
            for (unsigned im = 0U; im < L::kRowTiles; ++im)
                if (L::wave_row(wave) + 16U * im < rows) ++ref;
            check(L::live_row_tiles(rows, wave) == ref, "live fragments equal the reference mask");
        }
}

}  // namespace

int main() {
    using gm::Schedule;
    constexpr auto m64 = Schedule::pretile_m64;
    static_assert(gm::kPrefillWideMinRows == 256U);
    static_assert(gm::prefill_wide_schedule(m64, 256U, true, true) == Schedule::pretile_m128);
    static_assert(gm::prefill_wide_schedule(Schedule::pretile_m128, 4096U, true, true) == Schedule::pretile_m128);
    static_assert(gm::prefill_wide_schedule(m64, 255U, true, true) == m64);
    static_assert(gm::prefill_wide_schedule(m64, 4096U, true, false) == m64);
    static_assert(gm::prefill_wide_schedule(m64, 4096U, false, true) == m64);
    static_assert(gm::prefill_wide_schedule(Schedule::pretile_m32, 300U, true, true) == Schedule::pretile_m32);
    static_assert(gm::prefill_wide_schedule(Schedule::short_wmma, 300U, true, true) == Schedule::short_wmma);
    // The FP16 program's incumbent candidate for every row count, and the switch's effect on it.
    for (unsigned rows = 1U; rows <= 9000U; ++rows)
        for (bool prefill : {false, true}) {
            const auto incumbent = gm::pretile_schedule(rows, prefill);
            check(gm::prefill_wide_schedule(incumbent, rows, prefill, false) == incumbent, "off keeps the incumbent");
            const auto wide = gm::prefill_wide_schedule(incumbent, rows, prefill, true);
            const bool moves = prefill && rows >= 256U;
            check(wide == (moves ? Schedule::pretile_m128 : incumbent), "on moves prefill >= 256 rows only");
            check(gm::pretile_descriptor_rows(wide) >= gm::pretile_descriptor_rows(incumbent) ||
                      incumbent == Schedule::short_wmma, "descriptor rows never shrink");
        }
    check_layout<128U, 4U, 20480U>();
    check_layout<256U, 2U, 30720U>();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("hip-prefill-wide-tile host tests: PASS");
    return EXIT_SUCCESS;
}
