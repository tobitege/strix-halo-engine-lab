#pragma once

#include "strix/moe/activation_policy.hpp"
#if defined(__HIPCC__)
#include "strix/env_flags.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#endif

#include "strix/weight/formats/microscaled.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <span>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GROUPED_ROWS_HD __host__ __device__
#else
#define STRIX_GROUPED_ROWS_HD
#endif

namespace strix::core { struct Nvfp4Bf16ScaleCache; }

namespace strix::moe_core::grouped_microscaled {

namespace packed = strix::weight::microscaled;
inline constexpr unsigned kMaxTiles = 65535U;

// One expert and up to one backend row tile of its routed activations.
// Larger groups provide additional descriptors with advanced row pointers.
// Input and output strides are in elements, and buffers must not overlap.
struct TileRows {
    packed::PackedMatrix weights;
    const std::uint16_t* input{};
    float* output{};
    std::size_t input_row{};
    std::size_t output_row{};
    unsigned rows{};
};

// Weight decode form of a tile launch (backend-neutral trait). reference: PackedOperand::decode_bf16. shift: NVFP4 tiles
// use PackedOperand::decode_bf16_shift, bitwise the same BF16 operands with fewer instructions (MXFP8 keeps decode_bf16).
enum class Decode : std::uint8_t { reference, shift };

// Schedule of a tile launch (backend-neutral trait; never changes bits). staged: the incumbent K16 tile with a register
// lookahead of one step. tall: the slab ring of moe_core/grouped_tall_plan.hpp (128-row CTAs, one weight decode per CTA
// and stage, asynchronous copies, one barrier per stage); refused where the backend has no tall body or the shape does not
// fit. narrow: decode-height CTAs (few rows, few waves, a small stage) for launches whose live tile rows fit one of them,
// so a 1..32-row expert tile neither stages nor holds LDS for 256 rows and more CTAs stay resident per compute unit;
// refused where the shape does not fit its stage; a backend without a narrow body runs staged. automatic: the backend's
// resolve_schedule below. register_decode: HIP wave32 M16/M32 decode with an A-only LDS stage and in-register B.
// It preserves grouped BF16 tile bits. Choosing grouped BF16 in place of packed R1 is a FAST numerical change.
// histogram: gated register decode, with the staged narrow body below the calibrated crossover.
// sparse_decode: use the singleton-to-M8 HIP schedule where supported, otherwise automatic. The BF16 K16 chain
// is identical. The resident dispatcher also uses a one-block CSR for plans in this schedule's sparse regime.
// short_wmma uses the same sparse CSR and BF16 identity with an N128 panel, shared A and interleaved W13.
// pretile_m32/m64 use that N128 image with up to two/four M16 fragments from one expert per descriptor.
// pretile_m128: the same image and BF16 words; a 128-row descriptor runs on one 8-wave CTA (WideM128Layout) that
// decodes each K32 step of its column panel once into LDS (same bits as pretile_m64 per row).
enum class Schedule : std::uint8_t {
    automatic, staged, tall, narrow, register_decode, histogram, sparse_decode, short_wmma, pretile_m32, pretile_m64,
    pretile_m128
};

constexpr bool is_sparse_decode(Schedule schedule) {
    return schedule == Schedule::sparse_decode || schedule == Schedule::short_wmma;
}

inline constexpr unsigned kSparseDecodeRows = 8U;
inline constexpr unsigned kPretileDecodeRows = 64U;
inline constexpr unsigned kPretileM64MinRows = 256U;
// 128-row descriptors from 1,024 pass rows: at top-8 of 128 experts that is >= 64 rows per expert on average,
// so most experts fill both M64 halves of the shared-decode CTA.
inline constexpr unsigned kPretileM128MinRows = 1024U;
// Prompt passes of at least this many rows keep the incumbent tall tile program (hip_target_schedule) instead of the
// BF16 register-WMMA pretile program. Both run the same ascending K16 chain per output, so the choice is a schedule,
// never a change of bits (gfx1151 Inkling2-mini FAST, last-row logits byte-identical at every piece height). Measured
// on gfx1151, 9,122-token prompt, pretile vs tile prefill ms by piece rows: 512 6,243 / 7,631, 1,024 5,827 / 6,305,
// 2,048 5,333 / 5,416, 4,096 5,040 / 4,949, 8,192 4,710 / 4,473 (35,176 tokens at 8,192: 21,589 / 20,432).
inline constexpr unsigned kPretilePromptMaxRows = 4096U;

// forced: < 0 = the height rule, 1 = every prompt height may take the pretile program (the earlier rule),
// 0 = no prompt pass takes it. Decode and verify passes (prefill == false) are never affected.
constexpr bool pretile_prompt_admitted(unsigned rows, bool prefill, int forced = -1) {
    if (!prefill) return true;
    if (forced >= 0) return forced == 1;
    return rows < kPretilePromptMaxRows;
}

constexpr unsigned pretile_descriptor_rows(Schedule schedule) {
    if (schedule == Schedule::pretile_m32) return 32U;
    if (schedule == Schedule::pretile_m64) return 64U;
    if (schedule == Schedule::pretile_m128) return 128U;
    return 0U;
}

// m128: the BF16 program's shared-decode form is admitted (default off, register_wmma::pretile_m128_enabled).
constexpr Schedule pretile_schedule(unsigned rows, bool prefill, bool m128 = false) {
    if (rows <= kSparseDecodeRows) return Schedule::short_wmma;
    if (prefill && m128 && rows >= kPretileM128MinRows) return Schedule::pretile_m128;
    return prefill && rows >= kPretileM64MinRows ? Schedule::pretile_m64 : Schedule::pretile_m32;
}

// pretile_m128 CTA: 8 waves over a 128-row descriptor and one column panel, N128 (gate/up and fused programs) or N256
// (plain down programs). Per K32 step every thread stages kLoads A vectors (BF16 U4) and decodes kDecodes
// (column, K16) weight tiles, once per CTA, into a [column][K32] stage; after the publish barrier wave w runs
// kRowTiles x kColumnTiles WMMA per K16 from rows wave_row(w) and columns wave_column(w); a second barrier retires
// the readers. Both stages keep one spare vector per row (80-byte stride). The K16 chain of every output stays
// ascending from +0, so the bits equal pretile_m64's.
template<unsigned PanelColumns>
struct WideM128Layout {
    static_assert(PanelColumns == 128U || PanelColumns == 256U);
    static constexpr unsigned kRows = 128U;
    static constexpr unsigned kWaves = 8U;
    static constexpr unsigned kThreads = kWaves * 32U;
    static constexpr unsigned kStageK = 32U;
    static constexpr unsigned kRowWaves = PanelColumns == 128U ? 4U : 2U;
    static constexpr unsigned kColumnWaves = kWaves / kRowWaves;
    static constexpr unsigned kWaveRows = kRows / kRowWaves;
    static constexpr unsigned kWaveColumns = PanelColumns / kColumnWaves;
    static constexpr unsigned kRowTiles = kWaveRows / 16U;
    static constexpr unsigned kColumnTiles = kWaveColumns / 16U;
    static constexpr unsigned kStageVectors = kStageK / 8U;
    static constexpr unsigned kRowVectors = kStageVectors + 1U;
    static constexpr unsigned kLdsBytes = (kRows + PanelColumns) * kRowVectors * 16U;
    static constexpr unsigned kLoads = kRows * kStageVectors / kThreads;
    static constexpr unsigned kDecodes = PanelColumns * (kStageK / 16U) / kThreads;
    static_assert(kLoads * kThreads == kRows * kStageVectors && kDecodes * kThreads == PanelColumns * 2U);

    STRIX_GROUPED_ROWS_HD static constexpr unsigned load_row(unsigned thread, unsigned load) {
        return (load * kThreads + thread) / kStageVectors;
    }
    STRIX_GROUPED_ROWS_HD static constexpr unsigned load_vector(unsigned thread, unsigned load) {
        return (load * kThreads + thread) % kStageVectors;
    }
    STRIX_GROUPED_ROWS_HD static constexpr unsigned decode_column(unsigned thread, unsigned decode) {
        return (decode * kThreads + thread) / 2U;
    }
    STRIX_GROUPED_ROWS_HD static constexpr unsigned decode_k16(unsigned thread, unsigned decode) {
        return (decode * kThreads + thread) % 2U;
    }
    STRIX_GROUPED_ROWS_HD static constexpr unsigned wave_row(unsigned wave) { return wave / kColumnWaves * kWaveRows; }
    STRIX_GROUPED_ROWS_HD static constexpr unsigned wave_column(unsigned wave) {
        return wave % kColumnWaves * kWaveColumns;
    }
    // Live M16 fragments of a wave: descriptor rows are contiguous from 0, so the fragment mask is a uniform count.
    STRIX_GROUPED_ROWS_HD static constexpr unsigned live_row_tiles(unsigned rows, unsigned wave) {
        const unsigned first = wave_row(wave);
        if (rows <= first) return 0U;
        const unsigned tiles = (rows - first + 15U) / 16U;
        return tiles < kRowTiles ? tiles : kRowTiles;
    }
};

#if defined(__HIPCC__)
namespace register_wmma {
// An explicit STRIX_HIP_MOE_PRETILE_WIDE wins ("1" on, anything else off). Unset, the wide program follows the
// serve's single load-time pretile decision (serve::hip_pretile_load, admitted by memory): the wide program reads
// the same pretile image and its ids equal W2 in every measured cell, so it rides the image.
inline bool wide_pretile_enabled() {
    static const int forced = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_PRETILE_WIDE"));
    return forced >= 0 ? forced == 1 : ::strix::serve::hip_pretile_load::enabled();
}

// Both the wide and short programs use the expanded image. Price either
// explicit arm before binding the load-time decision.
inline bool wide_pretile_planned() {
    const int forced = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_PRETILE_WIDE"));
    return forced >= 0 ? forced == 1 : true;
}

// The <= 8-row WMMA program on the pretile image. An explicit STRIX_HIP_MOE_SHORT_WMMA wins ("1" on, anything else
// off); unset, it follows the wide program, i.e. the same memory-admitted load-time pretile decision (the
// ladder S3 measured SHORT_WMMA=1 + PRETILE_WIDE=1: C1 +3.7 %, C8/C32/C64 +20 %, ids == W2).
inline bool short_wmma_enabled() {
    static const int forced = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_SHORT_WMMA"));
    return forced >= 0 ? forced == 1 : wide_pretile_enabled();
}

// SP3 format trait of the short program (TURBO, STRIX_HIP_MOE_SP3_SHORT=1): SP3 expert banks get their own N128 image
// at load (core::microscaled_pretile::Sp3WideOperand) and decode on the short register-WMMA program with BF16
// arithmetic. Off (default): SP3 experts keep their packed-rows route. NVFP4 / MXFP8 banks are untouched either way.
inline bool sp3_short_enabled() {
    static const bool on = envcfg::flag("STRIX_HIP_MOE_SP3_SHORT", false, EnvFlagMatch::exact);
    return on;
}

// Schedule::pretile_m128 binds where the BF16 wide program binds pretile_m64 (STRIX_HIP_MOE_PRETILE_M128=0 disables).
// Default ON (12-04: b8 prefill -5.8 %, C1/C32/C64 tie, ids equal). EXACT: each row keeps the pretile_m64 operand words and K16 chain. One startup receipt; down
// programs on N % 256 outputs take the N256 panel (register_wmma::launch_wide_pretile).
inline bool pretile_m128_enabled() {
    static const bool enabled = [] {
        const bool on = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_PRETILE_M128")) != 0;
        using N128 = WideM128Layout<128U>;
        using N256 = WideM128Layout<256U>;
        std::fprintf(stderr, "strix-hip-moe-pretile-m128/v2 enabled=%d rows=128 waves=8 k=%u w13=n128:%ux%u lds=%u "
                     "w2=n256:%ux%u lds=%u class=exact\n", on ? 1 : 0, N128::kStageK, N128::kRowWaves,
                     N128::kColumnWaves, N128::kLdsBytes, N256::kRowWaves, N256::kColumnWaves, N256::kLdsBytes);
        return on;
    }();
    return enabled;
}

// STRIX_HIP_MOE_PRETILE_PROMPT: unset = the prompt height rule (pretile_prompt_admitted); "1" = every prompt height may
// take the BF16 pretile program (the earlier rule); anything else = no prompt pass takes it. One startup receipt.
inline int pretile_prompt_forced() {
    static const int forced = [] {
        const int value = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_PRETILE_PROMPT"));
        std::fprintf(stderr, "strix-hip-moe-pretile-prompt/v1 rule=%s tile_from_rows=%u class=exact\n",
                     value < 0 ? "height" : value == 1 ? "all" : "none", kPretilePromptMaxRows);
        return value;
    }();
    return forced;
}

}  // namespace register_wmma
#endif

[[nodiscard]] constexpr bool sparse_down_combine_rows(unsigned combine_rows, unsigned max_tile_rows) {
    return combine_rows != 0U && combine_rows == max_tile_rows && max_tile_rows <= kSparseDecodeRows;
}

constexpr Schedule hip_target_schedule(bool grouped, bool histogram) {
    if (!grouped) return Schedule::automatic;
    return histogram ? Schedule::histogram : Schedule::sparse_decode;
}

// The first two histogram bins count experts with one or two assignments.
// A zero crossover has no calibration. Sparse experts must be a minority
// before the pass pays for the register schedule (even with a hot expert).
inline constexpr unsigned kMinRegisterRowsPerExpert = 3U;

struct DecodeHistogram {
    unsigned assignments, active_experts, one_row, two_rows;

    STRIX_GROUPED_ROWS_HD constexpr bool use_register(unsigned rows_per_expert) const {
        return rows_per_expert >= kMinRegisterRowsPerExpert && active_experts != 0U &&
               one_row + two_rows < active_experts - (one_row + two_rows) &&
               std::uint64_t(assignments) >= std::uint64_t(active_experts) * rows_per_expert;
    }
};

inline constexpr unsigned kRegisterDecodeStageK = 64U;

// Resolution of Schedule::automatic (backend-neutral; the backend supplies its CTA heights and whether the launch shape
// fits the K stage shared by its tall and narrow bodies): narrow when the host-known bound on live tile rows fits one
// narrow CTA, or when the host-known mean live rows per tile does (a taller tile then runs ceil(max / narrow_rows) narrow
// row slices, the short slices exit; measured faster than the tall CTA while the mean stays within one narrow CTA);
// narrow_rows 0 = no narrow body; else tall where it fits, else staged. Every schedule stores the same bits, so the
// choice never changes a row's result (batch invariance holds across it).
STRIX_GROUPED_ROWS_HD constexpr Schedule resolve_schedule(Schedule requested, unsigned max_tile_rows, unsigned narrow_rows,
                                                          bool stage_fits, unsigned mean_tile_rows = 0U) {
    if (requested != Schedule::automatic) return requested;
    if (!stage_fits) return Schedule::staged;
    const auto fits_narrow = [narrow_rows](unsigned rows) { return rows != 0U && rows <= narrow_rows; };
    return fits_narrow(max_tile_rows) || fits_narrow(mean_tile_rows) ? Schedule::narrow : Schedule::tall;
}

// Operand form of a tile launch (backend-neutral trait). bf16_tile: the tile family above (Decode / Schedule). small_f16
// (FAST, bit-changing): tiles of any row count on the small-M schedule of the f16 tile family
// (core/f16_tile_gemm_small.hpp with core/microscaled_f16_staging.hpp): the codes are FP16 WMMA operands held in
// registers (one weight read per row block, no LDS stage for B), one FP32 multiplier per scale group on the accumulator,
// the outer scale at the store. Rows with any |BF16 input| > 65280 (or nonfinite input) use packed BF16 WMMA.
// Row r's bits depend on its own inputs and the shape only (not on the tile's other rows,
// its position in the tile, the row tile count or the row block count), so one form serves every row count of a launch
// class (a lone decode row, a cohort, a verify window) with the same bits per row. Needs max_tile_rows >= 1, inputs %
// 128 == 0, outputs % 64 == 0, tiles x row blocks within the y grid (fits_small, checked for both legs of a visit
// before any of it is submitted) and every expert matrix's codes 16-byte and scale plane 4-byte aligned
// (fits_small_matrix, admitted on the host before descriptors can select the form); the activated (epilogue) launches
// refuse it. Each row block reads the tile's weights again, so a tall tile (prefill) belongs to the
// BF16 tile: the caller selects the form per launch class.
enum class Form : std::uint8_t { bf16_tile, small_f16 };

// FP16 overflows at 65520 (RNE). BF16's adjacent magnitudes are 65280 (0x477f) and 65536 (0x4780).
STRIX_GROUPED_ROWS_HD constexpr bool small_f16_needs_bf16(std::uint16_t bits) { return (bits & 0x7FFFU) >= 0x4780U; }

// Row plan of the small form: CTAs of 16 row_tiles rows (row_tiles 1 for tiles of <= 16 rows, else 2), row_blocks of them
// per tile (y grid = tiles x row_blocks); {0, 0} refuses (no rows).
struct SmallRows {
    unsigned row_tiles, row_blocks;
};
STRIX_GROUPED_ROWS_HD constexpr SmallRows small_rows(unsigned max_tile_rows) {
    if (max_tile_rows == 0U) return {0U, 0U};
    const unsigned row_tiles = max_tile_rows <= 16U ? 1U : 2U;
    const unsigned block = 16U * row_tiles;
    return {row_tiles, max_tile_rows / block + (max_tile_rows % block != 0U ? 1U : 0U)};
}

// Grouped N128 keeps its schedule and packed bank when changing arithmetic.
enum class Arithmetic : std::uint8_t { bf16, pretile_fp16, pretile_fp16_post_down };

STRIX_GROUPED_ROWS_HD constexpr bool is_fp16(Arithmetic mode) {
    return mode != Arithmetic::bf16;
}

STRIX_GROUPED_ROWS_HD constexpr bool folds_router_weight(Arithmetic mode) {
    return mode == Arithmetic::pretile_fp16;
}

STRIX_GROUPED_ROWS_HD constexpr unsigned pretile_fp16_k16(unsigned step) {
    return 2U * (step % 2U) + step / 2U;
}

// Normal E4M3 codes have three fraction bits and exponent bias 7.
STRIX_GROUPED_ROWS_HD constexpr std::uint16_t fp16_bits_of_normal_e4m3(unsigned byte) {
    constexpr unsigned f16_fraction_bits = 10U, e4m3_fraction_bits = 3U;
    constexpr unsigned f16_bias = 15U, e4m3_bias = 7U;
    return static_cast<std::uint16_t>((byte << (f16_fraction_bits - e4m3_fraction_bits)) +
                                      ((f16_bias - e4m3_bias) << f16_fraction_bits));
}
static_assert(fp16_bits_of_normal_e4m3(0x38U) == 0x3C00U);  // 1.0
static_assert(fp16_bits_of_normal_e4m3(0x08U) == 0x2400U);  // 2^-6, smallest normal
static_assert(fp16_bits_of_normal_e4m3(0x7EU) == 0x5F00U);  // 448, largest finite
static_assert(fp16_bits_of_normal_e4m3(0x4BU) == 0x4580U);  // 2^2 x 1.375 = 5.5

// The FP16 pretile uses the raw block scale. The matrix's FP32 outer scale
// is applied after accumulation. Keep the full code-domain contract callable on host.
STRIX_GROUPED_ROWS_HD inline std::uint16_t fp16_nvfp4_scale_bits(std::uint8_t code) {
    if (code >= 0x08U && code <= 0x7eU) return fp16_bits_of_normal_e4m3(code);
    const float scale = packed::PackedOperand<packed::MatrixFormat::nvfp4>::decode_scale(code);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(scale));
#else
    std::uint16_t bits = 0x7e00U;  // Invalid unsigned E4M3 scale, quiet NaN.
    (void)weight::ieee_half::encode_finite(scale, bits);
    return bits;
#endif
}

struct Args {
    const TileRows* tiles{};
    unsigned count{};
    unsigned inputs{};
    unsigned outputs{};
    const unsigned* tile_count{};  // Optional device count, bounded by count.
    const unsigned* failure{};     // Optional device plan failure word.
    unsigned max_tile_rows{};      // Host-known upper bound on live tile rows; zero means unknown.
    // Optional rebase of activation pointers into a separate region: p -> rebase_to + (p - rebase_from). The plain
    // binding applies it to each tile's input (the down projection reading the region); the activated gate-up binding
    // applies it to pair_rows[t].input, where tile t stores its BF16 activations (pair_rows = the down tiles).
    const std::uint16_t* rebase_from{};
    std::uint16_t* rebase_to{};
    // Short WMMA also uses this pairing to identify interleaved W13
    // columns when the activation is submitted separately for diagnosis.
    const TileRows* pair_rows{};
    float gate_cap{};
    float up_cap{};
    moe::ExpertActivation activation = moe::ExpertActivation::softcapped_swiglu;
    Decode decode{Decode::reference};
    Schedule schedule{Schedule::automatic};
    Form form{Form::bf16_tile};
    // Host-known mean live rows per tile (ceil(assignments / experts)); zero means unknown. Schedule choice only.
    unsigned mean_tile_rows{};
    const unsigned* register_selected{};  // CSR verdict for Schedule::histogram.
    const unsigned* descriptor_experts{};
    const core::Nvfp4Bf16ScaleCache* nvfp4_scales{};  // Indexed by expert, optional.
    const std::uint8_t* nvfp4_pretile{};  // Same expert order, K64 and N from the selected schedule.
    Arithmetic arithmetic{Arithmetic::bf16};
    const float* activation_weights{};  // FP16 W13 only, indexed by expert-major assignment.
    const unsigned* activation_begins{};  // CSR descriptor -> first expert-major assignment.
};

// The down projection with the expert activation as its row prologue (CUDA tile): a tile row whose descriptor input is
// image + a x input_row (the BF16 activation row of assignment a that the activation launch would have stored) reads
// the [gate | up] FP32 row of that same assignment at gate_up + a x gate_up_row, the activation launch's own input, and
// stores its sums at out + (descriptor output - gate_up). The assignment comes from the descriptor's INPUT, so a plan
// whose down outputs are permuted against its inputs still activates the row the separate down would have read.
struct ActivatedDown {
    const float* gate_up{};  // base of the gate-up FP32 rows = base of the descriptors' outputs
    float* out{};            // base of the down rows of this launch, disjoint from gate_up
    float gate_cap{};
    float up_cap{};
    const std::uint16_t* image{};  // base the descriptors' inputs address (never read: the activation is computed)
    std::size_t gate_up_row{};     // elements between [gate | up] rows (the activation launch's input stride)
    // FAST class only (lever moe-route-fold, never EXACT): the route weight of the row's assignment multiplies the
    // activation before its BF16 store (expert_activation::encode<.., Weighted>), so the down rows arrive weighted
    // and the combine adds them unweighted. Null: the exact form. [assignment], expert-major (the plan's weights).
    const float* weights{};
};

// Shape of the prologue form: a [gate | up] row holds both halves, the tile holds every row of a descriptor, and the
// caps are those of a softcapped SwiGLU. `rows`, `output_tile`: the backend's tile form. `out` receives output rows at
// the descriptors' offsets from gate_up (outputs == 2 x inputs: one [gate | up] row is one output row).
constexpr bool activated_down_admits(const Args& args, const ActivatedDown& source, unsigned rows, unsigned output_tile) {
    return source.gate_up != nullptr && source.out != nullptr && source.out != source.gate_up &&
           source.image != nullptr && source.gate_up_row >= 2U * std::size_t{args.inputs} &&
           args.inputs != 0U && args.outputs == 2U * args.inputs && args.outputs % output_tile == 0U &&
           args.max_tile_rows != 0U && args.max_tile_rows <= rows && args.form == Form::bf16_tile &&
           args.arithmetic == Arithmetic::bf16 && args.activation == moe::ExpertActivation::softcapped_swiglu &&
           !args.rebase_from && !args.rebase_to && source.gate_cap > 0.0F && source.up_cap > 0.0F;
}

// The gate-up projection with the gather as its row prologue (CUDA tile; visit cut, site gather_gate_up): a tile row
// whose descriptor input is image + a x input_row (the gathered BF16 copy of assignment a's token row, which the
// gather launch would have stored) reads the FP32 token row assignment_rows[a] of `input` and encodes each element
// with the gather's function (weight::scalar_float::bf16_encode): the same BF16 A pairs, no gathered copy.
struct GatheredGateUp {
    const float* input{};                    // source token rows, FP32 (the gather's input)
    std::size_t input_stride{};              // elements
    const std::uint32_t* assignment_rows{};  // expert-major assignment -> source token (the gather's map)
    const std::uint16_t* image{};            // base the descriptors' inputs address (never read, never written)
};

// Shape of the gathered form: the tile holds every row of a descriptor (`rows`, `output_tile`: the backend's tile
// form), BF16 arithmetic without a rebase, and token rows that hold a whole input row.
constexpr bool gathered_gate_up_admits(const Args& args, const GatheredGateUp& source, unsigned rows,
                                       unsigned output_tile) {
    return source.input != nullptr && source.assignment_rows != nullptr && source.image != nullptr &&
           args.inputs != 0U && args.inputs % 2U == 0U && source.input_stride >= args.inputs &&
           args.outputs != 0U && args.outputs % output_tile == 0U && args.max_tile_rows != 0U &&
           args.max_tile_rows <= rows && args.form == Form::bf16_tile && args.arithmetic == Arithmetic::bf16 &&
           !args.rebase_from && !args.rebase_to && !args.pair_rows;
}

// Args of a gate-up whose tiles read their input rows in place: a tile whose input is gather_from + first x input_row
// (the address of a gathered copy that is never written) reads its row r from gather_from + gather_rows[first + r] x
// input_row, the BF16 image of the token rows (grouped_rows::token_rows), row for row the gather's copy.
struct IndirectArgs : Args {
    const std::uint32_t* gather_rows{};
    const std::uint16_t* gather_from{};
};

// Row plan of a grouped tile launch (backend-neutral; the CUDA tile and tall launches and the HIP tile launch bind it):
// grid y = row slices of cta_rows rows over the tallest descriptor tile, whose live rows the launch bounds by
// max_tile_rows (0 = unknown) and the plan by its descriptor capacity tile_capacity. A slice past a shorter tile's rows
// leaves before any barrier. Example: 129 live rows at 128 rows per CTA take 2 slices, an unknown bound with a 256-row
// capacity also 2.
STRIX_GROUPED_ROWS_HD constexpr unsigned tile_row_slices(unsigned max_tile_rows, unsigned tile_capacity,
                                                         unsigned cta_rows) {
    const unsigned rows = max_tile_rows == 0U || max_tile_rows > tile_capacity ? tile_capacity : max_tile_rows;
    return cta_rows == 0U ? 0U : rows / cta_rows + (rows % cta_rows != 0U ? 1U : 0U);
}

// A wave projects one or two consecutive M16 fragments from an expert's
// 32-row panel. Only the last panel can have one fragment or be empty.
inline constexpr unsigned kWavePanelRows = 32U;
STRIX_GROUPED_ROWS_HD constexpr unsigned wave_row_tiles(unsigned rows, unsigned panel) {
    const unsigned full = rows / kWavePanelRows;
    if (panel < full) return 2U;
    if (panel > full) return 0U;
    return (rows % kWavePanelRows + 15U) / 16U;
}

// Reserve a second worker for a hot expert while keeping sparse plans from
// dispatching one CTA for every row slice of the tallest possible descriptor.
constexpr unsigned wave_row_workers(unsigned max_tile_rows, unsigned tile_capacity) {
    const unsigned panels = tile_row_slices(max_tile_rows, tile_capacity, kWavePanelRows);
    return panels < 2U ? panels : 2U;
}

// Counts expert panels at both candidate row heights before output tiling.
// Build this from actual expert counts, excluding empty experts and padding.
struct RowHistogram {
    std::uint64_t live_rows{};
    std::uint64_t panels64{};
    std::uint64_t panels128{};
    unsigned max_rows{};

    constexpr bool operator==(const RowHistogram&) const = default;
};

constexpr RowHistogram row_histogram(std::span<const unsigned> valid_rows) {
    RowHistogram result{};
    for (const unsigned rows : valid_rows) {
        result.live_rows += rows;
        result.panels64 += tile_row_slices(rows, rows, 64U);
        result.panels128 += tile_row_slices(rows, rows, 128U);
        if (rows > result.max_rows) result.max_rows = rows;
    }
    return result;
}

// Shape and grid of a small-form launch (Form::small_f16): the one predicate its launcher and the dispatcher's
// preflight of a whole visit share. Each CTA covers kSmallOutputs outputs (one projection panel) of one tile's row
// block over K in kSmallInputs steps; the y grid holds tiles x row blocks.
inline constexpr unsigned kSmallInputs = 128U, kSmallOutputs = 64U, kSmallGridY = 65535U;
inline bool fits_small(const Args& args) {
    const auto plan = small_rows(args.max_tile_rows);
    return args.tiles && args.count >= 1U && args.count <= kMaxTiles && plan.row_tiles != 0U &&
           args.inputs >= kSmallInputs && args.inputs % kSmallInputs == 0U && args.outputs >= kSmallOutputs &&
           args.outputs % kSmallOutputs == 0U && args.count <= kSmallGridY / plan.row_blocks;
}

// An expert matrix the small form may read (host admission, before descriptors select the form): the shape of
// fits_small, 16-byte code rows and a 4-byte aligned scale plane. The form loads scale bytes as 4-byte words (NVFP4:
// four groups; MXFP8: two groups, or one 2-byte pair), and with inputs % 128 every row's codes and scales keep the
// alignment of the plane's start. The BF16 tile's own admission (fits_rows) does not require it.
inline bool fits_small_matrix(const packed::PackedMatrix& w, unsigned inputs, unsigned outputs) {
    return w.codes && w.block_scales && w.rows == outputs && w.columns == inputs && inputs >= kSmallInputs &&
           inputs % kSmallInputs == 0U && outputs >= kSmallOutputs && outputs % kSmallOutputs == 0U &&
           reinterpret_cast<std::uintptr_t>(w.codes) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(w.block_scales) % 4U == 0U;
}

inline bool fits_args(const Args& args, unsigned k, unsigned n) {
    return args.tiles && args.count >= 1U && args.count <= kMaxTiles &&
           args.inputs >= k && args.inputs % k == 0U && args.outputs >= n && args.outputs % n == 0U;
}

template <packed::MatrixFormat Format>
inline bool fits_rows(const TileRows& tile, unsigned inputs, unsigned outputs, unsigned k, unsigned m) {
    const auto& w = tile.weights;
    constexpr auto code_alignment = packed::PackedOperand<Format>::kCodes;
    constexpr auto max_input = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    constexpr auto max_output = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!w.codes || !w.block_scales || w.rows != outputs || w.columns != inputs ||
        inputs < k || outputs == 0 || inputs % k != 0 ||
        reinterpret_cast<std::uintptr_t>(w.codes) % code_alignment != 0 ||
        !tile.input || !tile.output || tile.rows == 0 || tile.rows > m ||
        tile.input_row < inputs || tile.output_row < outputs || tile.input_row % 8U != 0 ||
        reinterpret_cast<std::uintptr_t>(tile.input) % 16U != 0 ||
        tile.rows > max_input / tile.input_row || tile.rows > max_output / tile.output_row ||
        outputs > max_input / inputs) return false;
    if (w.row_order != packed::RowOrder::contiguous &&
        (w.row_order != packed::RowOrder::interleaved_halves || w.rows % 2U != 0)) return false;
    if constexpr (Format == packed::MatrixFormat::sp3) {
        return inputs % packed::PackedOperand<Format>::kBlockColumns == 0U &&
               w.outer_scale >= static_cast<float>(weight::sp::kMinBase) &&
               w.outer_scale <= static_cast<float>(weight::sp::kMaxBase) &&
               w.outer_scale == static_cast<float>(static_cast<int>(w.outer_scale));
    } else if constexpr (Format == packed::MatrixFormat::nvfp4) {
        return std::isfinite(w.outer_scale) && w.outer_scale >= 0.0F;
    } else if constexpr (Format == packed::MatrixFormat::affine4) {
        return inputs % packed::kAffine4BlockColumns == 0U;
    } else {
        return true;
    }
}

}  // namespace strix::moe_core::grouped_microscaled
