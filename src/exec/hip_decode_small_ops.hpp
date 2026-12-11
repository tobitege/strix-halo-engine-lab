#pragma once

#include "strix/env_flags.hpp"

#include <cstdio>

namespace strix::exec::hip_decode {

// Launch fusions under evaluation in the integrated decode measurement. Resolve
// once per process so eager execution and graph capture select the same schedule.
inline bool small_ops_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_DECODE_SMALL_OPS", true, EnvFlagMatch::exact);
    return enabled;
}

// Decode residual fusions (one-row read + norm, cohort lane conv + add): bit-exact with the split leaves (ids equal
// EXACT and FAST, C1 and C64, both orders; C1/C8 rechecked when made default) and fewer launches per step, so default
// ON; "0" restores the split chain. Receipt once per process.
inline bool residual_fusion_enabled() {
    static const bool enabled = [] {
        const bool on = small_ops_enabled() &&
                        envcfg::flag("STRIX_HIP_DECODE_RESIDUAL_FUSION", true, EnvFlagMatch::exact);
        std::fprintf(stderr, "strix-hip-decode-residual-fusion/v1 enabled=%d class=exact\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
}

// Admission of a fused residual step: decode only (prefill keeps the split chain) and a
// site whose rows the engine has bound to the fused body's shape.
inline bool residual_fusion_admitted(bool prefill, bool bound) {
    return bound && !prefill && residual_fusion_enabled();
}

// The add-free bank readout + layer-input RMS of a prefill chunk as one launch, one block per row
// (core/residual_transition_hip.hpp: the separate leaves' bits, so the program's identity is unchanged; the readout
// row is not re-read by a separate norm leaf). STRIX_HIP_PREFILL_READ_NORM=1, default off; receipt once per process.
inline bool prefill_read_norm_enabled() {
    static const bool enabled = [] {
        const bool on = env_flag_default_off("STRIX_HIP_PREFILL_READ_NORM");
        std::fprintf(stderr, "strix-hip-prefill-read-norm/v1 enabled=%d grid=rows class=exact\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
}

// Admission of the prefill read + norm: a prefill chunk whose rows the engine has bound (whole rows of the width).
inline bool prefill_read_norm_admitted(bool prefill, bool bound) {
    return bound && prefill && prefill_read_norm_enabled();
}

constexpr bool fuse_small_ops(bool enabled, unsigned rows) {
    return enabled && rows == 1U;
}

template <class Fused, class Split>
decltype(auto) dispatch_small_ops(bool admitted, const Fused& fused, const Split& split) {
    // A launch failure is returned directly. A split retry could repeat a state write.
    if (admitted) return fused();
    return split();
}

// All leaves use one stream. An enqueue failure stops submission at that leaf.
template <class Status, class... Launch>
Status submit_leaves(Status success, const Launch&... launch) {
    auto status = success;
    (void)(((status = launch()) == success) && ...);
    return status;
}

// Both operations are one-row and channel-owned, so they may be submitted
// together when their ranges are compatible and no verify tape is in use.
template <class TryFused, class Convolve, class Add>
void submit_convolve_add(const TryFused& try_fused, const Convolve& convolve, const Add& add) {
    if (try_fused()) return;
    convolve();
    add();
}

}  // namespace strix::exec::hip_decode
