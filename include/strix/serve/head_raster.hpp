#pragma once

// Output-major raster of the shared FP32 softcap score rows (cuda_core::dense_bf16_fp32_softcap_rows): one DRAM read
// of the head per pass at any row count instead of one per 4-row tile (decode_geometry::head_raster). Schedule and
// cache-hint trait only: every (output, row) keeps its one-row chain, so EXACT and FAST bits are unchanged and do
// not depend on the live width. Default OFF until its device identity and timing receipts exist.

#include "strix/env_flags.hpp"

#include <cstdio>
#include <string>
#include <string_view>

namespace strix::serve {

inline constexpr auto kHeadRasterControl = "STRIX_CUDA_HEAD_RASTER";
inline constexpr std::string_view kHeadRasterIdentity = "dense-bf16-fp32-softcap-raster@1";

[[nodiscard]] inline bool head_raster_parse(const char* raw) {
    return envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
}

[[nodiscard]] inline bool head_raster_enabled() {
    static const bool enabled = envcfg::flag(kHeadRasterControl, false, EnvFlagMatch::exact);
    return enabled;
}

// Pitched short rows (2..8 score rows at a padded logit pitch): one head read per pass instead of one per 4-row
// tile, same one-row chain per (output, row), so bits are identical in every tier. Default ON;
// STRIX_CUDA_HEAD_PITCHED_ROWS=0 restores the tile-4 batch for A/B.
[[nodiscard]] inline bool head_pitched_rows_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_HEAD_PITCHED_ROWS", true, EnvFlagMatch::exact);
    return enabled;
}

// Few-output BF16 rows of the FP32 grid entry (cuda_core::dense_fp32_rows_grid; the 128-expert router of a multi-row
// step): one row per CTA row (decode_geometry::dense_fma_rows_split) instead of the short-row bucket (4 CTAs at 8
// rows). Same one-row chain per (output, row), so bits are identical in every tier. Default ON; the server and the
// command line reach it only here (one read per process): STRIX_CUDA_ROUTER_ROWS_SPLIT=0 restores the short-row
// bucket for the leave-one-out A/B.
inline constexpr auto kRouterRowsSplitControl = "STRIX_CUDA_ROUTER_ROWS_SPLIT";

[[nodiscard]] inline bool router_rows_split_parse(const char* raw) {
    return envcfg::parse_flag(raw, true, EnvFlagMatch::exact);
}

[[nodiscard]] inline bool router_rows_split_enabled() {
    static const bool enabled = envcfg::flag(kRouterRowsSplitControl, true, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline std::string head_raster_receipt(bool on, unsigned rows_per_tile, unsigned min_rows) {
    std::string out = "strix-head-raster/v1 state=";
    out += on ? "on" : "off";
    out += " identity=";
    out += kHeadRasterIdentity;
    out += " rows_per_tile=" + std::to_string(rows_per_tile) + " min_rows=" + std::to_string(min_rows);
    out += head_pitched_rows_enabled() ? " pitched=on" : " pitched=off";
    out += " outputs_per_warp=2|1 order=output-major cache=default bits=identical";
    return out;
}

// One line at the first head launch of the process whenever the switch was set (also "1" -> on, other -> off).
inline void report_head_raster_once(unsigned rows_per_tile, unsigned min_rows) {
    static const bool printed = [&] {
        if (envcfg::lookup_unrecorded(kHeadRasterControl) != nullptr)
            std::fprintf(stderr, "%s\n", head_raster_receipt(head_raster_enabled(), rows_per_tile, min_rows).c_str());
        return true;
    }();
    (void)printed;
}

}  // namespace strix::serve
