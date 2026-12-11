#pragma once
// Stage layout, policy and coordinate maps of the sm_120 grouped MXFP8 expert tile (moeport phase 2 part F, the MXFP8 coda body;
// docs: wave4/merge/moeport-SPEC.md). Host and device: the kernel (grouped_mxfp8.cuh) and the host fixture use the same maps.
// Tile table, plan form and quantiser rule (attribution in src/core/NOTICE.md):
// The projection uses mma.sync m16n8k32 kind::mxf8f6f4.block_scale e4m3 x e4m3, ue8m0 per 32.
//
// Operands. Expert e: weight codes N x K E4M3 row-major (byte o K + k), scales N x K / 32 UE8M0 (byte o K / 32 + k / 32), one
// FP32 expert scale. Activation image: row i codes at i K, scales at i K / 32 (the quantiser below writes this form).
// Policy: the small-M TilePolicy of grouped_w4a4_layout.hpp (BM routed rows = mma n side, BN outputs = mma m side, Stages) is
// reused as the selection key; the MXFP8 body takes BM, BN and Stages from it and fixes BK = 128 inputs per stage (the
// reference MXFP8 BK). Warp grid = TileLayout<BN, BM> of the W4A4 layout (same warps, same m16 x n8 fragment ownership).
// Stage = BN weight rows then BM activation rows; a stage row holds 128 code bytes, then 4 UE8M0 bytes (one per 32-input block),
// then 12 pad bytes (144 B pitch = 36 words: the 8 rows of a fragment start on banks 4 g (mod 32), so the LDS.32 of lane (g, t)
// at word 8 kb + t (+ 4) hits bank 4 g + t + const: conflict-free).
// MMA order per accumulator: stage ascending, 32-input block ascending (one m16n8k32 per block): k32 order, independent of BM,
// BN, the row count and the other rows, so every policy and every M produce the same bits for a given (row, output).
#include <cstddef>
#include <cstdint>

#include "grouped_w4a4_layout.hpp"

#if defined(__CUDACC__)
#define STRIX_GMX8_HD __host__ __device__ __forceinline__
#else
#define STRIX_GMX8_HD inline
#endif

namespace strix::cuda::core::grouped_mxfp8::sm120 {

namespace w4 = ::strix::cuda::core::grouped_w4a4::sm120;
using w4::SmallMTile;
using w4::SmallM16N32;
using w4::SmallM16N64;
using w4::SmallM64N64;
using w4::SmallM128N64;
using w4::kPlanPadding;
using w4::plan_expert_word;
using w4::plan_row_end_word;
using w4::plan_live_word;
using w4::plan_words;
using w4::cdiv;

inline constexpr unsigned kBlock = 32U;                  // inputs per UE8M0 scale (MX block)
inline constexpr unsigned kStageInputs = 128U;           // BK: inputs per pipeline stage
inline constexpr unsigned kBlocksPerStage = kStageInputs / kBlock;
inline constexpr unsigned kRowBytes = 144U, kScaleOffset = 128U;
inline constexpr unsigned kDefaultSharedBytes = 48U * 1024U, kMaxSharedBytes = 99U * 1024U;
static_assert(kRowBytes % 16U == 0U && kScaleOffset % 16U == 0U && (kRowBytes / 4U) % 32U == 4U);

// MXFP8 image of a small-M policy P (any grouped_w4a4 TilePolicy): same BM / BN / Stages, BK 128.
template <class P>
struct Policy {
    static constexpr unsigned kBM = P::kBM, kBN = P::kBN, kBK = kStageInputs, kStages = P::kStages;
    using Layout = w4::TileLayout<kBN, kBM>;
    static constexpr unsigned kThreads = Layout::threads;
    static constexpr unsigned kStageRows = kBN + kBM;
    static constexpr unsigned kStageBytes = kStageRows * kRowBytes;
    static constexpr unsigned kSmemBytes = kStages * kStageBytes;
    static_assert(kStages >= 2U && kSmemBytes <= kMaxSharedBytes, "policy fits one CTA");
    static_assert(Layout::row_fragments >= 1U && Layout::column_fragments >= 1U);
};
static_assert(Policy<SmallM128N64>::kSmemBytes == 82944U && Policy<SmallM16N32>::kThreads == 32U);

// Same selection as the W4A4 small-M table (plan tile rows, K).
STRIX_GMX8_HD constexpr SmallMTile select_small_m_tile(unsigned plan_tile_rows, unsigned inputs) {
    return w4::select_small_m_tile(plan_tile_rows, inputs);
}

// Stage copy: chunk c < 8 (BN + BM) is 16 code bytes, part c % 8 of stage row c / 8; scale chunk c < BN + BM is the 4 UE8M0
// bytes of stage row c. Stage row r < BN: weight row r of the CTA; else activation row r - BN of the CTA.
STRIX_GMX8_HD constexpr unsigned stage_offset(unsigned stage_row, unsigned byte) { return stage_row * kRowBytes + byte; }

// Fragment maps (m16n8k32, 8-bit A / B): lane (g = lane / 4, t = lane % 4).
//   A regs: {row g, bytes 4t} {row g + 8, 4t} {row g, 16 + 4t} {row g + 8, 16 + 4t} of the 32-byte block.
//   B regs: {row g, 4t} {row g, 16 + 4t}.
//   Scales (scale_vec::1X, byte 0, thread 0): A row g + 8 (lane & 1) (lanes t 0 / 1 supply rows g / g + 8), B row g.
//   Accumulator z: output g + 8 (z >> 1), row 2 t + (z & 1).
template <class P>
STRIX_GMX8_HD unsigned warp_outputs(unsigned warp) {
    using L = typename Policy<P>::Layout;
    return (warp % L::warp_column_groups) * L::warp_columns;
}
template <class P>
STRIX_GMX8_HD unsigned warp_rows(unsigned warp) {
    using L = typename Policy<P>::Layout;
    return (warp / L::warp_column_groups) * L::rows_per_warp;
}
template <class P>
STRIX_GMX8_HD unsigned a_row(unsigned warp, unsigned mt, unsigned lane, unsigned reg) {
    return warp_outputs<P>(warp) + 16U * mt + lane / 4U + 8U * (reg & 1U);
}
STRIX_GMX8_HD unsigned a_byte(unsigned kb, unsigned lane, unsigned reg) { return 32U * kb + 16U * (reg >> 1U) + 4U * (lane % 4U); }
template <class P>
STRIX_GMX8_HD unsigned b_row(unsigned warp, unsigned nt, unsigned lane) {
    return Policy<P>::kBN + warp_rows<P>(warp) + 8U * nt + lane / 4U;  // stage row
}
STRIX_GMX8_HD unsigned b_byte(unsigned kb, unsigned lane, unsigned reg) { return 32U * kb + 16U * reg + 4U * (lane % 4U); }
template <class P>
STRIX_GMX8_HD unsigned a_scale_row(unsigned warp, unsigned mt, unsigned lane) {
    return warp_outputs<P>(warp) + 16U * mt + lane / 4U + 8U * (lane & 1U);
}
template <class P>
STRIX_GMX8_HD unsigned acc_output(unsigned warp, unsigned mt, unsigned lane, unsigned z) {
    return warp_outputs<P>(warp) + 16U * mt + lane / 4U + 8U * (z >> 1U);
}
template <class P>
STRIX_GMX8_HD unsigned acc_row(unsigned warp, unsigned nt, unsigned lane, unsigned z) {
    return warp_rows<P>(warp) + 8U * nt + 2U * (lane % 4U) + (z & 1U);
}
// n8 blocks of the warp holding live rows (warp-uniform bound for B loads and MMAs).
template <class P>
STRIX_GMX8_HD unsigned live_blocks(unsigned warp, unsigned rows) {
    const unsigned first = warp_rows<P>(warp);
    if (rows <= first) return 0U;
    const unsigned n = (rows - first + 7U) / 8U;
    constexpr unsigned fragments = Policy<P>::Layout::row_fragments;
    return n < fragments ? n : fragments;
}

// Quantizing gate-up epilogue (grouped_mxfp8.cuh store_quantized_gate). A 64-output gate-up tile x loads weight rows
// expert_small_m::paired_gate_channel: fragments mt 0-1 hold gate channels [32 x, 32 x + 32), mt 2-3 the paired up channels,
// so the tile owns one whole 32-channel MX block of every activation row it computes. For row parity z, value (mt, half) of
// lane (g = lane / 4, t = lane % 4) is accumulator z + 2 half (output g + 8 half, row 2 t + z) = channel 16 mt + 8 half + g of
// the block. The eight lanes of one t (lane xor 4 / 8 / 16) hold the 32 channels of one (row, block); lane t (g 0) stores the
// scale. A narrower tile (32 outputs) does not own a block: the split activation and row quantizer stay in place there.
inline constexpr unsigned kGateQuantizeOutputs = 2U * kBlock;
STRIX_GMX8_HD constexpr bool gate_quantize_tile(SmallMTile tile) { return tile.outputs == kGateQuantizeOutputs; }
STRIX_GMX8_HD constexpr unsigned gate_quantize_accumulator(unsigned z, unsigned half) { return z + 2U * half; }
STRIX_GMX8_HD constexpr unsigned gate_quantize_channel(unsigned mt, unsigned half, unsigned lane) {
    return 16U * mt + 8U * half + lane / 4U;
}
STRIX_GMX8_HD constexpr bool gate_quantize_scale_lane(unsigned lane) { return lane < 4U; }

// Activation quantiser rule (reference _mxfp8_block): per 32-input block, raw = amax * (1 / 448) (one FP32 RN product), UE8M0
// exponent = raw rounded UP to a power of two (exponent bits of raw + 0x7fffff), 0 if raw <= 2^-127, at most 254, 255 if raw is
// NaN; code = E4M3 RN satfinite of x * inverse, inverse = 2^(127 - e) exactly (e 0: 2^127, e 254: 2^-127, e 255: 0).
STRIX_GMX8_HD std::uint32_t rule_bits(float x) { return __builtin_bit_cast(std::uint32_t, x); }
STRIX_GMX8_HD float rule_float(std::uint32_t u) { return __builtin_bit_cast(float, u); }
STRIX_GMX8_HD std::uint8_t act_block_exponent(float amax) {
    const float raw = amax * (1.0F / 448.0F);
    if (raw != raw) return 255U;
    if (raw <= rule_float(0x00400000U)) return 0U;
    const std::uint32_t e = ((rule_bits(raw) + 0x007FFFFFU) & 0x7F800000U) >> 23U;
    return static_cast<std::uint8_t>(e < 254U ? e : 254U);
}
STRIX_GMX8_HD float act_block_inverse(std::uint8_t e) {
    if (e == 255U) return 0.0F;
    return e == 254U ? rule_float(0x00400000U) : rule_float(static_cast<std::uint32_t>(254U - e) << 23U);
}

}  // namespace strix::cuda::core::grouped_mxfp8::sm120

#undef STRIX_GMX8_HD
