// Site masks of the tiled dense projection (q8_rows::tiled, src/hip_dense_f16_tiled.hpp): which sites take the vector
// epilogue (STRIX_QPF2K_DENSE_VEC_SITES) and which take the lean pinned form 4 (STRIX_QPF2K_DENSE_LEAN_SITES). Both
// traits change only the store width / register assignment of the same per-output arithmetic, so every mask gives the
// same bits. Backend-neutral policy: the backend reads the environment and calls these resolvers.
//
// Bits as site_enabled: 1 GDN in, 2 GDN out, 4 QSA q|k|v, 8 QSA out, 32 shared down, 64 GDN in as BF16 rows (FAST).
// Defaults: VEC 69 (1|4|64) and LEAN 40 (8|32). Qwen one node, T 8192, logits identical in every arm: VEC 79 + LEAN 40
// measured exact -35 ms and FAST -67 ms per request, bits 2 and 8 of VEC measured no gain (docs/optimizations.md,
// "Dense vector epilogue and lean form as site traits").
#pragma once

namespace strix::dense_site_masks {

inline constexpr unsigned kVecDefault = 69U;
inline constexpr unsigned kLeanDefault = 40U;
inline constexpr unsigned kGdnInBit = 1U;

// value: the integer the environment spells, -1 when unset (envcfg::integer(name, -1)). A negative value keeps the
// default; 0 disables every site. gdn_vec_epilogue = false (STRIX_QPF2K_GDN_VEC_EPILOGUE=0) clears the GDN input bit.
[[nodiscard]] constexpr unsigned resolve_vec(int value, bool gdn_vec_epilogue) noexcept {
    const unsigned mask = value >= 0 ? static_cast<unsigned>(value) : kVecDefault;
    return gdn_vec_epilogue ? mask : mask & ~kGdnInBit;
}
[[nodiscard]] constexpr unsigned resolve_lean(int value) noexcept {
    return value >= 0 ? static_cast<unsigned>(value) : kLeanDefault;
}

}  // namespace strix::dense_site_masks
