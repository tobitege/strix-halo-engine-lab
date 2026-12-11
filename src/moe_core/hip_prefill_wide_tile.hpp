#pragma once

// TURBO prefill wide tile (STRIX_HIP_PREFILL_MOE_WIDE, default off).
//
// Design: from 256 prefill tokens every expert's routes run as 128-row descriptors (a partial descriptor skips its
// dead M16 fragments) on one 8-wave CTA that decodes each K32 step of its column panel once into LDS (N128 4x2
// waves for gate/up with the fused activation, N256 2x4 waves for down), FP16 WMMA operands (BF16 activations
// converted, weights decoded to FP16, outer scale at the store) and FP32 accumulation.
//
// Home: the tile and LDS layout are WideM128Layout (grouped_microscaled_rows.hpp), the body is
// register_wmma::project_m128 with its Fp16 trait, the operands are the TURBO FP16 pretile trait
// (Arithmetic::pretile_fp16, lowprec::GroupedDecodeCapability::hip_fp16, TURBO profile + HIP gfx1151 only), and the
// fused activation and slot-order combine are the ones the FP16 pretile program already binds. This header only
// selects the 128-row schedule for that program; without the switch the FP16 program keeps pretile_m64.
// The K16 chain inside the M128 FP16 body is ascending; the M64 FP16 body runs 0,2,1,3 per
// K64, so the bits differ from STRIX_HIP_MOE_FP16 alone (TURBO class, bit-changing).

#include "grouped_microscaled_rows.hpp"
#include "strix/lowprec/hip_grouped_fp16.hpp"

#include <cstdio>

namespace strix::moe_core::grouped_microscaled {

// TURBO prefill takes the M64/M128 unified program from 256 tokens; below it the short program runs.
inline constexpr unsigned kPrefillWideMinRows = 256U;

// The FP16 pretile program's schedule with the wide tile: only prefill passes of >= kPrefillWideMinRows rows whose
// incumbent candidate is a pretile M64/M128 descriptor move to pretile_m128; every other candidate is kept.
STRIX_GROUPED_ROWS_HD constexpr Schedule prefill_wide_schedule(Schedule candidate, unsigned rows, bool prefill,
                                                               bool wide) {
    if (!wide || !prefill || rows < kPrefillWideMinRows) return candidate;
    return candidate == Schedule::pretile_m64 || candidate == Schedule::pretile_m128 ? Schedule::pretile_m128
                                                                                    : candidate;
}

#if defined(__HIPCC__)
namespace register_wmma {
// Only "1" is on, and only after the shared resolver admitted it (lowprec::request_hip_prefill_moe_wide: TURBO,
// HIP, STRIX_HIP_MOE_FP16). One startup receipt.
inline bool prefill_wide_enabled() {
    static const bool enabled = [] {
        const bool on = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_PREFILL_MOE_WIDE")) == 1 &&
                        ::strix::lowprec::hip_prefill_moe_wide_admitted();
        std::fprintf(stderr, "strix-hip-prefill-moe-wide/v1 enabled=%d min_rows=%u rows=128 k=32 operands=fp16 "
                     "class=turbo\n", on ? 1 : 0, kPrefillWideMinRows);
        return on;
    }();
    return enabled;
}
}  // namespace register_wmma
#endif

}  // namespace strix::moe_core::grouped_microscaled
