#pragma once

#include "strix/env_flags.hpp"
#include "strix/qpf2k_defaults.hpp"

#include <cstdint>

namespace strix::qsa_cache_only {

// STRIX_QSA_CACHE_ONLY (default on; =0, the baseline, STRIX_QPF2K_DEFAULTS=0 or a GSQ model keep the full step): the known
// prefill runtime marks the last layer's indexed-attention step of a headless block that stops after it (STRIX_PREFILL_PIPE
// bit 64, no step observer), or the prefix rows of the final block's terminal-row QSA cone (opt-in STRIX_QSA_FINAL_CONE=1).
// Nothing reads those rows' attention outputs, so the QSA prefill launcher writes only the layer's persistent
// state: the required input projections (index_k, k, v), the k norm and rotation, and the raw index-key / KV append.
inline bool enabled() noexcept { return qpf2k::long_context_item_enabled("STRIX_QSA_CACHE_ONLY"); }

// QSA input projection matrix bitmask matching {index_q, index_k, q, k, v}.
inline constexpr unsigned kMatrixIndexQ = 1U << 0U;
inline constexpr unsigned kMatrixIndexK = 1U << 1U;
inline constexpr unsigned kMatrixQ = 1U << 2U;
inline constexpr unsigned kMatrixK = 1U << 3U;
inline constexpr unsigned kMatrixV = 1U << 4U;
inline constexpr unsigned kAllInputMatrices = kMatrixIndexQ | kMatrixIndexK | kMatrixQ | kMatrixK | kMatrixV;
// Persistent-state writes depend only on index_k, k and v; index_q and q are dead in cache_only mode.
inline constexpr unsigned kCacheOnlyRequiredInputs = kMatrixIndexK | kMatrixK | kMatrixV;
inline constexpr unsigned kCacheOnlySkippedInputs = kMatrixIndexQ | kMatrixQ;
static_assert((kCacheOnlyRequiredInputs | kCacheOnlySkippedInputs) == kAllInputMatrices &&
              (kCacheOnlyRequiredInputs & kCacheOnlySkippedInputs) == 0U);

// STRIX_QSA_CACHE_ONLY_SKIP_Q (opt-in: default OFF, =1 requests it; needs STRIX_QSA_CACHE_ONLY, so the baseline,
// STRIX_QPF2K_DEFAULTS=0 and a GSQ owner keep it off). Contract only: it states which input matrices a cache-only
// step may leave unprojected (Q and idxQ, kCacheOnlySkippedInputs). No launcher binds the mask yet, so setting the
// switch changes no launch today; a launcher that binds it does so behind this same switch. It stays opt-in, and
// in the numerical cache identity, until a same-build device receipt shows the persistent K/V and raw index keys
// bit-identical with it on.
inline bool skip_queries_enabled() noexcept {
    static const bool requested = envcfg::flag("STRIX_QSA_CACHE_ONLY_SKIP_Q", false);
    return requested && enabled();
}

[[nodiscard]] constexpr unsigned input_skip_mask(bool cache_only, bool skip_queries) noexcept {
    return (cache_only && skip_queries) ? kCacheOnlySkippedInputs : 0U;
}

[[nodiscard]] inline unsigned active_input_skip_mask(bool cache_only) noexcept {
    return input_skip_mask(cache_only, skip_queries_enabled());
}

// STRIX_QSA_FINAL_CONE (opt-in: default OFF, =1 requests it; needs STRIX_QSA_CACHE_ONLY, so the baseline,
// STRIX_QPF2K_DEFAULTS=0 and a GSQ owner keep the full-block step): when the final-block cone
// (STRIX_PREFILL_FINAL_CONE) stops right after the terminal layer's indexed-attention step, rows [0, split_row)
// only need persistent KV/index writes (cache_only=true), while [split_row, rows) run full QSA reading the
// complete causal prefix written on the same stream. It stays opt-in, and in the numerical cache identity, until
// a same-build device receipt shows logits and every state payload bit-identical to the unsplit step, including
// row counts off the 32-row grid.
inline bool terminal_cone_enabled() noexcept {
    static const bool requested = envcfg::flag("STRIX_QSA_FINAL_CONE", false);
    return requested && enabled();
}

// The QSA prefill launcher groups the rows of ONE launch greedily from the launch's first row: 256-row input
// launches while at least 256 rows are left, then 128, then the 64/32/16/8-row forms on the remainder. Two
// launches therefore keep the single launch's LADDER grouping only when the first launch ends on the coarsest
// group boundary: the single launch still had a whole coarsest group left at each earlier boundary, and the
// second launch starts with exactly the rows the single launch had left there. This is that boundary (a
// multiple of the 32-row grid of the FP16 input and output groups).
//
// The grid does NOT keep every row in the single launch's kernel form. The tiled input and output projections
// admit a launch by its own row count (q8_rows::tiled::min_rows, 512 by default, src/hip_dense_f16_tiled.hpp):
// a full tail of fewer than 512 rows leaves the tiled form the unsplit step ran those rows in and takes the
// 256/128-row input launches and the 64/32-row output groups instead, and these are the rows whose output
// becomes logits. The output launch also chunks on a 4 GiB input span, so at T8192 the split and unsplit steps
// can sit on different sides of that test. Identity for those rows rests on the incumbent routing contract
// ("a call runs either form, the bits are the same"), the one short prompts already rely on, not on this grid.
// The device receipt therefore has to cover full tails < 512 and >= 512 rows and one T8192 case.
inline constexpr std::uint32_t kTerminalConeGridRows = 256U;

// Returns the row at which to split the terminal-layer QSA step into [0, split) cache_only + [split, rows) full,
// or 0 for no split. The split is cone_first rounded DOWN to the launch grid, so the cache-only prefix never
// reaches a row the cone reads and neither launch moves a row into a different ladder remainder form (a split
// off the grid would). A full tail under the tiled row floor still changes from the tiled form to the ladder
// form (see kTerminalConeGridRows). The full tail keeps QSA prefill row admission: rows a multiple of 8 and at
// least min_chunk_rows of them. grid_rows must be a non-zero multiple of 32.
[[nodiscard]] constexpr std::uint32_t terminal_cone_split_row(std::uint32_t rows,
                                                              std::uint32_t cone_first,
                                                              std::uint32_t grid_rows = kTerminalConeGridRows,
                                                              std::uint32_t min_chunk_rows = 16U) noexcept {
    if (!grid_rows || (grid_rows % 32U) != 0U) return 0U;
    if (!cone_first || cone_first >= rows || (rows % 8U) != 0U) return 0U;
    const std::uint32_t split = cone_first / grid_rows * grid_rows;
    if (!split || (rows - split) < min_chunk_rows) return 0U;
    return split;
}

// Set on the launching thread for the duration of the marked step's launch only.
inline thread_local bool active = false;

class Scope {
public:
    explicit Scope(bool on) noexcept : previous_(active) { active = on; }
    ~Scope() { active = previous_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    bool previous_;
};

}  // namespace strix::qsa_cache_only
