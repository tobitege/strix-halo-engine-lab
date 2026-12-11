#pragma once
// Shared FP16 WMMA tile GEMM for short-K strided row batches on v_wmma_f32_16x16x16_f16:
//   y[b][r][n] = sum_k fp16(a[b][r][k]) * w[b][n][k]   (b < batches, r < rows, n < N, k < K)
//
// Class: FAST (not an exact FP32 chain). Arithmetic contract (same as core/f16_dense_tall.hpp): a is rounded to FP16 by
// the _Float16 cast (RNE, finite values beyond the FP16 range become inf, NaN stays NaN); the weights are FP16 as stored;
// per output one WMMA chain from +0 over the 16-wide k units in ascending order (FP32 accumulation in hardware order).
// The bits do not depend on the grid, the CTA count or the row count of a launch.
//
// Why a second geometry next to f16_dense_tall: that core streams A fragments straight from global memory per lane with a
// one-unit lookahead and stages a whole 256-column weight block (36.9 KB LDS, one CTA per CU). It is built for long K
// (in >= 1024). With K = 256 / 512 (GLM MLA absorb / out) it measured 2.2x / 1.4x SLOWER than the exact FP32 VALU GEMM
// (latency-bound: 4 / 8 stages per CTA, no CTA overlap). This core is a classic tile GEMM for that regime:
//   CTA   : 128 rows x 128 columns, 256 threads = 8 waves as 4 (rows, 32 each) x 2 (columns, 64 each);
//           wave tile 32 x 64 = 2 x 4 WMMA tiles (64 accumulator VGPRs).
//   stage : K step 32 (two 16-wide units). A (FP32 -> FP16 at staging, once per element per CTA) and W go to one
//           20 KB LDS stage (rows of 32 halves + 8 pad: b128 fragment reads are bank-conflict free); the next stage's
//           global loads are issued before this stage's WMMAs (register prefetch), so 2-3 CTAs fit one CU and one CTA's
//           loads / epilogue overlap another's WMMAs.
//           A may instead arrive as FP16 bits (Args::a16, e.g. the FP16 image its producer stored): loaded as is,
//           half the A bytes, the same operand bits as the FP32 -> FP16 staging of the values it was made from.
//   W     : Layout::NK = w[n][k] (k contiguous): two b128 loads per thread and stage, stored as is.
//           Layout::KN = w[k][n] (n contiguous): lane = k loads 16 columns (two b128) and writes them transposed with
//           16 ds_store_b16 (a wave writes 64 contiguous bytes per store), so no transposed weight copy is kept.
//   grid  : x = column tile (fastest), y = 128-row block, z = batch: the column CTAs of one row block run back to back
//           and read their A tile from L2; a batch's weights (all its row blocks) stay L2-resident.
// Store policy: where a finished sum goes (default RawStore: y[b][r][n] = sum, FP32; Bf16Store: the bf16 image
// attn_core tile::to_bf16(sum) (RNE, the operand bits a bf16 WMMA consumer makes of the FP32 sum) as u16 at the same
// element strides, half the output bytes; the sums themselves are unchanged).
//   put(b, r, n, v): row r < rows, column n, v = the chain's sum. One call per output.
// Limits (callers check with fits()): K % 32 == 0, N % 128 == 0, rows >= 1, 16-byte aligned a / w / y row starts.
// Resident Q8_0 projection policy (resident-q8-f16-tile-v1, FAST):
//   a16 = fp16_rne(a), w16 = fp16_rne(float(code) * float(d)), with signed int8 code and stored FP16 scale d.
//   Tight NK rows use Q8Storage blocks (34 bytes / 32 values). Each 128-row CTA stages each live column's block once
//   per K32 step, then uses the same ascending FP16 WMMA chain and FP32 stores. No expanded weight image is stored.
//   Projections sharing A can pair 64-column panels in a CTA. Partial panels mask loads and stores.
//   K must be a multiple of 32. Resident validation requires 16-byte aligned A and weight bases. Outputs are tight FP32.
#if defined(__HIPCC__)
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "attn_core/wmma_types.hpp"
#include "core/dense_row_plan.hpp"
#include "core/round_store.hpp"
#include "core/controller_mix.hpp"
#include "core/nvfp4_bf16_table.hpp"
#include "core/q8_f16_staging.hpp"
#include "core/lowbit_f16_staging.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/group_indexer.hpp"
#include <hip/hip_runtime.h>
#endif

#include "strix/device/decode_geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::core::f16_tile_gemm {
inline constexpr unsigned kBM = 128, kBN = 128, kBK = 32, kThreads = 256;
inline constexpr unsigned kPitch = kBK / 2U + 4U;  // dwords per LDS row: 16 data + 4 pad (80 bytes)

// Plain BF16 projection geometry. All shapes keep the same lane layout within each 16x16 fragment.
template <bool Compact = false, bool FewRows = false>
struct Bf16TileShape {
    static_assert(!(Compact && FewRows));
    static constexpr unsigned row_tiles = Compact || FewRows ? 1U : 2U;
    static constexpr unsigned col_tiles = Compact ? 2U : 4U;
    static constexpr unsigned rows = Compact ? 32U : FewRows ? device::decode_geometry::dense_few_rows_tile : kBM;
    static constexpr unsigned panel = 16U * col_tiles;
    static constexpr unsigned threads = Compact || FewRows ? 2U * rows : kThreads;
    static_assert(threads / 2U >= panel);
};
using Bf16FewRowsShape = Bf16TileShape<false, true>;

// Two waves share one activation tile and each owns 16 columns of the panel.
struct Bf16ShortRowsShape {
    static constexpr unsigned row_tiles = 1U, col_tiles = 1U;
    static constexpr unsigned rows = 16U, panel = 32U, threads = 64U;
};

// Register-direct placement of the fixed identity (1..64 rows in one CTA): four waves, each owning one 16-column
// fragment of a 64-column panel. A is staged once per K64 stage in LDS (double buffer, one barrier per stage) and
// shared by the four waves; B goes from global memory straight into each lane's fragment (lane c reads the 16
// consecutive BF16 of its column for each K16 unit), prefetched one K64 stage ahead in registers. Bytes in flight
// are columns x 128 B (one K64 stage of every column), twice a K32 stage's.
struct Bf16RegisterRowsShape {
    static constexpr unsigned rows = 64U, max_row_tiles = 4U, waves = 4U, wave_col_tiles = 1U;
    static constexpr unsigned panel = 16U * wave_col_tiles * waves, threads = 32U * waves, stage_k = 64U;
    static constexpr unsigned units = stage_k / 16U;      // K16 units per stage
    static constexpr unsigned pitch = stage_k / 2U + 4U;  // dwords per LDS A row: 32 data + 4 pad
    static_assert(panel == kBN / 2U && rows == 16U * max_row_tiles && units == 4U);
};

// Opt-in placement of the fixed identity for rows 17..32: the 64-row tile's fragments and 64-column panel on two row
// waves. Each thread stages one activation row half and two weight column halves (columns c and c + 32).
struct Bf16Rows32Shape {
    static constexpr unsigned row_tiles = 1U, col_tiles = 4U;
    static constexpr unsigned rows = 32U, panel = 64U, threads = 64U;
    static constexpr unsigned weight_stages = panel / (threads / 2U);
    static_assert(panel == kBN / 2U && weight_stages == 2U);
};

enum class Layout { NK, KN };  // weight element (n, k) at w[n * ldw + k] (NK) or w[k * ldw + n] (KN)

// Strides in elements. a: (b, r, k) at a + b * a_batch + r * a_row + k; w: as Layout, + b * w_batch; y: (b, r, n) at
// y + b * y_batch + r * y_row + n.
struct Args {
    const float* a;
    const std::uint16_t* a16 = nullptr;  // when set: A is already FP16 bits (same strides), read instead of `a`. Same
                                         // bits as `a` when the producer stored static_cast<_Float16>(x) (RNE)
    std::size_t a_row, a_batch;
    const std::uint16_t* w;  // FP16 bits
    std::size_t w_ld, w_batch;
    float* y;
    std::size_t y_row, y_batch;
    unsigned rows, K, N, batches;
    // CTA order. 0 = (column tile, row block, batch); 1 = (column tile, batch, row block); 2 = groups of `group`
    // batches: (column tile x batch in group, row block, group). Placement only: the bits never depend on it.
    unsigned order = 0, group = 1;
};

inline bool fits(const Args& p) {
    return p.rows >= 1U && p.K >= kBK && p.K % kBK == 0U && p.N >= kBN && p.N % kBN == 0U && p.batches >= 1U && p.batches <= 65535U &&
           p.rows <= 65535U * kBM && p.order <= 2U && p.group >= 1U && p.batches % p.group == 0U && (p.order != 2U || p.N / kBN <= 65535U / p.group) && p.w_ld % 8U == 0U &&
           (p.a16 != nullptr ? p.a_row % 8U == 0U && p.a_batch % 8U == 0U && reinterpret_cast<std::uintptr_t>(p.a16) % 16U == 0U
                             : p.a_row % 4U == 0U && p.a_batch % 4U == 0U && reinterpret_cast<std::uintptr_t>(p.a) % 16U == 0U) &&
           p.w_batch % 8U == 0U &&
           reinterpret_cast<std::uintptr_t>(p.w) % 16U == 0U;
}

// Schedule of the packed-operand core (placement only: never changes bits). A CTA of 64 x WavesM threads covers
// 16 x RowTiles x WavesM rows x 128 columns: waves are WavesM (rows, 16 x RowTiles each) x 2 (columns, 64 each). One stage
// holds StageK inputs (StageK / 16 K16 units): barrier, publish (A copy, W decode once per CTA and stage), barrier,
// register prefetch of the next stage, WMMAs. Every form runs one
// WMMA chain per output from +0 over the K16 units in ascending order with rows at (row % 16), columns at (column % 16) and
// k at (k % 16) of each fragment, so all forms store the same bits.
template <unsigned RowTiles = 2, unsigned WavesM = 4, unsigned StageK = kBK, unsigned Columns = kBN>
struct TileSchedule {
    // 1-tile rows and 1..2 row waves serve decode-height expert tiles (grouped_microscaled::NarrowSchedule).
    static_assert((RowTiles == 1U || RowTiles == 2U || RowTiles == 4U) &&
                  (WavesM == 1U || WavesM == 2U || WavesM == 4U || WavesM == 8U) && (StageK == 32U || StageK == 64U));
    static constexpr unsigned kRowTiles = RowTiles, kWavesM = WavesM, kStageK = StageK;
    static_assert(Columns == kBN || Columns == 64U);
    static constexpr unsigned kColumns = Columns;
    static constexpr unsigned kWaveColumns = 64U;
    static constexpr unsigned kRows = 16U * RowTiles * WavesM, kThreads = (Columns / 2U) * WavesM, kUnits = StageK / 16U;
    static constexpr unsigned kPitch = StageK / 2U + 4U;  // dwords per LDS row: data + 4 pad
    static constexpr unsigned kAChunks = kRows * kUnits / kThreads, kWChunks = Columns * kUnits / kThreads;  // per thread
    static_assert(kRows * kUnits % kThreads == 0U && Columns * kUnits % kThreads == 0U && kWChunks >= 1U);
    // Descriptor shapes the schedule takes: every K16 step of a stage exists (inputs a multiple of StageK, so no stage
    // reads past an activation row or packed weight column) and whole 128-output CTAs. gemm_packed_bf16 refuses any
    // other shape before the grid.
    static constexpr bool admits(unsigned inputs, unsigned outputs) {
        return inputs >= StageK && inputs % StageK == 0U && outputs >= Columns && outputs % Columns == 0U;
    }
    struct alignas(16) Storage {
        std::uint32_t a[kRows][kPitch];  // row r: StageK FP16 / BF16 values of k (low half first)
        std::uint32_t b[Columns][kPitch];    // column n: StageK values of k
    };
    // The paired epilogue exchanges 2 x 8 rows x 64 columns FP32 per wave through the stage memory.
    static_assert(sizeof(Storage) >= 2U * WavesM * 8U * 64U * sizeof(float) && sizeof(Storage) <= 65536U);
};
// Four independent N16 waves share the A tile. Each thread stages a
// single K16 weight fragment, and each wave holds just one column tile.
template <unsigned RowTiles>
struct ColumnWaveSchedule : TileSchedule<RowTiles, 1U, 32U, 64U> {
    static constexpr unsigned kWaveColumns = 16U;
    static constexpr unsigned kThreads = 128U, kAChunks = 1U, kWChunks = 1U;
};

using IncumbentSchedule = TileSchedule<>;
using Storage = IncumbentSchedule::Storage;
static_assert(sizeof(Storage) == 20480 && IncumbentSchedule::kPitch == kPitch && IncumbentSchedule::kRows == kBM);

#if defined(__HIPCC__)
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
// A fragment stays 8 dwords (2 x ds_load_b128) and is bit-cast to Half16 only at the WMMA: a <16 x half> value makes
// gfx11 true16 codegen split and re-pack every dword (v_lshrrev_b32 + v_mov_b16, 192 VALU per stage measured).
typedef std::uint32_t Frag __attribute__((ext_vector_type(8), aligned(16)));

struct RawStore {
    float* y;
    std::size_t y_row, y_batch;
    __device__ __forceinline__ void put(unsigned b, unsigned r, unsigned n, float v) const {
        y[b * y_batch + r * y_row + n] = v;
    }
};

struct Bf16Store {
    std::uint16_t* y;
    std::size_t y_row, y_batch;
    __device__ __forceinline__ void put(unsigned b, unsigned r, unsigned n, float v) const {
        y[b * y_batch + r * y_row + n] = strix::attn_core::tile::to_bf16(v);
    }
};

// Bf16Store for a consumer that reads the FP32 sum itself when it is a NaN (moe_core::grouped_rows::combine_image):
// the BF16 image holds every non-NaN sum exactly as the consumer rounds it, and a NaN sum (whose low 16 payload bits
// and quiet bit an image cannot hold) is also kept whole at the same index of `exact`, with *nan_seen raised. No
// element of `exact` is written, and no page of it touched, while every sum is a number.
struct Bf16NanExactStore {
    std::uint16_t* y;
    float* exact;
    unsigned* nan_seen;
    std::size_t y_row, y_batch;
    __device__ __forceinline__ void put(unsigned b, unsigned r, unsigned n, float v) const {
        const std::size_t at = b * y_batch + r * y_row + n;
        y[at] = strix::attn_core::tile::to_bf16(v);
        preserve_nan(at, v);
    }

    // All lanes retain their own FP32 NaN before adjacent BF16 stores combine.
    __device__ __forceinline__ void put_adjacent(unsigned b, unsigned r, unsigned n, float v) const {
        const std::size_t row = b * y_batch + r * y_row;
        // The stride and descriptor offset are device data. Both lanes of a
        // packed pair must agree on alignment before exchanging their values.
        if (reinterpret_cast<std::uintptr_t>(y + row) % alignof(std::uint32_t) != 0U) {
            put(b, r, n, v);
            return;
        }
        const std::size_t at = row + n;
        const auto bits = static_cast<std::uint32_t>(strix::attn_core::tile::to_bf16(v));
        const auto peer = strix::hip_wave32_dpp::xor32<1>(bits);
        if ((n & 1U) == 0U) {
            const std::uint32_t word = bits | (peer << 16U);
            __builtin_memcpy(__builtin_assume_aligned(y + at, alignof(std::uint32_t)), &word, sizeof(word));
        }
        preserve_nan(at, v);
    }

private:
    __device__ __forceinline__ void preserve_nan(std::size_t at, float v) const {
        if ((strix::weight::scalar_float::f2u(v) & 0x7fffffffU) > 0x7f800000U) {
            exact[at] = v;
            atomicOr(nan_seen, 1U);
        }
    }
};




namespace detail {
__device__ __forceinline__ Frag fragment(const std::uint32_t* p) { return *reinterpret_cast<const Frag*>(p); }
// A staging trait whose operand is unscaled codes and whose per-group scale the core applies (kGroupK inputs per group).
template <class Staging> inline constexpr bool group_scaled = requires { Staging::kGroupK; };

struct LowBitMma {
    __device__ __forceinline__ Float8 operator()(Frag a, Frag b, Float8 sum) const {
        return STRIX_HIP_WMMA_F16(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), sum);
    }
};
using LowBitGroup = lowbit_f16::GroupAccumulator<Float8, LowBitMma>;
__device__ __forceinline__ std::uint32_t pack(float lo, float hi) {
    const _Float16 l = static_cast<_Float16>(lo), h = static_cast<_Float16>(hi);
    return static_cast<std::uint32_t>(__builtin_bit_cast(std::uint16_t, l)) |
           (static_cast<std::uint32_t>(__builtin_bit_cast(std::uint16_t, h)) << 16U);
}
}  // namespace detail

// Expand the common loop separately for dense FP16 and packed BF16 so the
// dense compiler input retains its original staging and instruction sequence.
#include "f16_tile_gemm_core.inc"

// Column pairing of a packed-operand tile (see core): the default keeps 128 consecutive columns per CTA. A pair type
// with kPaired = true gives the CTA logical columns [64 x, 64 x + 64) and the same columns + half, and receives
// put(row, column, sum, paired sum) for every live row and column < half instead of the store.
struct UnpairedColumns {
    static constexpr bool kPaired = false;
    unsigned half = 0U;
    __device__ void put(unsigned, unsigned, float, float) const {}
};

// Packed-operand A rows: row r of the tile is row r of the operand (DirectRows) or row map[r] (MappedRows: a grouped
// GEMM reading token rows in place of a gathered copy; same strides, same operand bits).
struct DirectRows {
    __device__ unsigned operator()(unsigned row) const { return row; }
};
struct MappedRows {
    const std::uint32_t* map;
    __device__ unsigned operator()(unsigned row) const { return map[row]; }
};

#define STRIX_F16_TILE_PACKED_OPERANDS
#include "f16_tile_gemm_core.inc"
#undef STRIX_F16_TILE_PACKED_OPERANDS

// A wave group owns 64 columns. Pair panels from the two halves of a
// projection group so that different projections can reuse the same LDS A tile.
// Keep adjacent panels together for a single projection.
inline constexpr unsigned kProjectionPanel = kBN / 2U;
template <class Projection, unsigned Capacity>
struct ProjectionGroup {
    Projection projections[Capacity];
    unsigned first_panel[Capacity + 1U];
    unsigned count;

    template <unsigned Panel = kProjectionPanel>
    constexpr void append(const Projection& projection) {
        projections[count] = projection;
        const unsigned panels = projection.outputs / Panel + (projection.outputs % Panel != 0U);
        first_panel[count + 1U] = first_panel[count] + panels;
        ++count;
    }
};
// Keep the contiguous kernels' argument layout independent of host projection strides.
struct Bf16Projection {
    const std::uint16_t* weights;
    unsigned outputs;
    float* output;
    bool round_bf16;
};
static_assert(sizeof(Bf16Projection) == offsetof(Bf16RowProjection, row_bytes));
template <unsigned Capacity> struct Bf16ProjectionGroup : ProjectionGroup<Bf16Projection, Capacity> {};
struct Q8WeightProjection {
    const std::uint8_t* weights;
    unsigned outputs;
    float* output;
};
static_assert(kBK == weight::Q8Storage::elements);
template <unsigned Capacity> using Q8WeightProjectionGroup = ProjectionGroup<Q8WeightProjection, Capacity>;

// Gated epilogue of a [forget, gain] pair (see core): flat [row][width] FP32 rows.
struct ControllerRows {
    const float* current;
    const float* message;
    float* output;
    unsigned width;
};

// Two row waves stage one 32x32 output tile with the same K32 stage as the incumbent.
struct alignas(16) Bf16CompactStorage {
    std::uint32_t a[Bf16TileShape<true>::rows][kPitch];
    std::uint32_t b[Bf16TileShape<true>::panel][kPitch];
};
static_assert(sizeof(Bf16CompactStorage) == 5120U);

// Four row waves share one staged 64-column weight panel for all live rows.
struct alignas(16) Bf16FewRowsStorage {
    std::uint32_t a[Bf16FewRowsShape::rows][kPitch];
    std::uint32_t b[Bf16FewRowsShape::panel][kPitch];
};
static_assert(sizeof(Bf16FewRowsStorage) == 10240U);

struct alignas(16) Bf16ShortRowsStorage {
    std::uint32_t a[Bf16ShortRowsShape::rows][kPitch];
    std::uint32_t b[Bf16ShortRowsShape::panel][kPitch];
};

struct alignas(16) Bf16Rows32Storage {
    std::uint32_t a[Bf16Rows32Shape::rows][kPitch];
    std::uint32_t b[Bf16Rows32Shape::panel][kPitch];
};
static_assert(sizeof(Bf16Rows32Storage) == 7680U);

#define STRIX_F16_TILE_PLAIN_BF16
#include "f16_tile_gemm_core.inc"
#undef STRIX_F16_TILE_PLAIN_BF16

#define STRIX_F16_TILE_Q8
#include "f16_tile_gemm_core.inc"
#undef STRIX_F16_TILE_Q8

// Only a pitched launch carries a weight leading dimension in elements.
template <bool kHalfTail, RoundStore Round, unsigned Capacity, class... Pitch>
__global__ __launch_bounds__(kThreads)
void bf16_projection_kernel(const float* a, unsigned rows, unsigned K, Bf16ProjectionGroup<Capacity> group,
                            Pitch... pitch) {
    static_assert(sizeof...(Pitch) <= 1U);
    std::size_t w_ld = K;
    ((w_ld = pitch), ...);
    const Args p{a, nullptr, K, 0U, nullptr, w_ld, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    core<kHalfTail, Capacity, false, false, Round>(p, lds, group);
}

template <bool kHalfTail, RoundStore Round, unsigned Capacity>
__global__ __launch_bounds__(Bf16TileShape<true>::threads)
void bf16_compact_projection_kernel(const float* a, unsigned rows, unsigned K, Bf16ProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, K, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Bf16CompactStorage lds;
    core<kHalfTail, Capacity, false, false, Round, AccumulatorTap, true>(p, lds, group);
}

template <bool kHalfTail, RoundStore Round, unsigned Capacity>
__global__ __launch_bounds__(Bf16FewRowsShape::threads)
void bf16_few_rows_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                     Bf16ProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_ld, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Bf16FewRowsStorage lds;
    core<kHalfTail, Capacity, false, false, Round, AccumulatorTap, false, true>(p, lds, group);
}

template <bool kHalfTail, RoundStore Round, unsigned Capacity>
__global__ __launch_bounds__(Bf16ShortRowsShape::threads)
void bf16_short_rows_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                       Bf16ProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_ld, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Bf16ShortRowsStorage lds;
    core<kHalfTail, Capacity, false, false, Round, AccumulatorTap, false, false, true>(p, lds, group);
}

template <bool kHalfTail, RoundStore Round, unsigned Capacity>
__global__ __launch_bounds__(Bf16Rows32Shape::threads)
void bf16_rows32_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                   Bf16ProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_ld, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Bf16Rows32Storage lds;
    core<kHalfTail, Capacity, false, false, Round, AccumulatorTap, false, false, false, true>(p, lds, group);
}

// Register-direct placement of the fixed identity (Bf16RegisterRowsShape): one CTA per 64-column panel holds every
// row of the call (RowTiles 16-row fragments, rows <= 16 RowTiles). Per output the operands are the other placements'
// (pack2<bf16> RNE of the FP32 rows, the BF16 weight bits) and the sum is the same ascending K16 chain from +0, so the
// stored bits are theirs; only where a fragment is computed changes. Rows past `rows` stage row 0 and columns past
// the projection read a valid weight row; neither is stored. The B fragment of lane c is the 16 consecutive BF16 of
// its column (the layout an LDS-staged fragment has), loaded from global memory one K64 stage ahead. A K tail
// (K % 64 != 0, K % 16 == 0) re-reads valid K16 units of the stage for the units past K and never multiplies them.
template <unsigned RowTiles, RoundStore Round, unsigned Capacity>
__global__ __launch_bounds__(Bf16RegisterRowsShape::threads)
void bf16_register_rows_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                          Bf16ProjectionGroup<Capacity> group) {
    using Shape = Bf16RegisterRowsShape;
    static_assert(RowTiles == 1U || RowTiles == 2U || RowTiles == 4U);
    namespace ops = strix::attn_core::tile;
    constexpr unsigned kRows = 16U * RowTiles, kU = Shape::units;
    // A stager units: (row, K16 unit) pairs of the stage, unit h = tid + threads j.
    constexpr unsigned kAUnits = kRows * kU, kAJ = (kAUnits + Shape::threads - 1U) / Shape::threads;
    __shared__ __attribute__((aligned(16))) std::uint32_t lds_a[2][kRows][Shape::pitch];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U, c = lane & 15U;
    const unsigned panel = blockIdx.x;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned col0 = (panel - group.first_panel[index]) * Shape::panel;
    const unsigned left = col0 < projection.outputs ? projection.outputs - col0 : 0U;
    // B: lane c of wave w owns column 16 w + c of the panel.
    const unsigned col = 16U * wave + c;
    const std::uint16_t* wp = projection.weights + static_cast<std::size_t>(col < left ? col0 + col : 0U) * w_ld;
    const float* arow[kAJ];
#pragma unroll
    for (unsigned j = 0; j < kAJ; ++j) {
        const unsigned r = (tid + Shape::threads * j) / kU;
        arow[j] = a + static_cast<std::size_t>(r < rows ? r : 0U) * K;
    }
    // K offset of unit u of the stage at k0; a unit past K reads unit 0 (valid, never multiplied).
    const auto unit_k = [&](unsigned k0, unsigned u) __attribute__((always_inline)) {
        return k0 + 16U * u < K ? k0 + 16U * u : k0;
    };

    Float4 ra[kAJ][4];
    U4 rb[kU][2], nb[kU][2];
    const auto load_a = [&](unsigned k0) __attribute__((always_inline)) {
#pragma unroll
        for (unsigned j = 0; j < kAJ; ++j) {
            const unsigned h = tid + Shape::threads * j;
            if (h >= kAUnits) continue;
            const float* p = arow[j] + unit_k(k0, h % kU);
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) ra[j][i] = *reinterpret_cast<const Float4*>(p + 4U * i);
        }
    };
    const auto load_b = [&](unsigned k0, U4 (&dst)[kU][2]) __attribute__((always_inline)) {
#pragma unroll
        for (unsigned u = 0; u < kU; ++u) {
            const std::uint16_t* q = wp + unit_k(k0, u);
            dst[u][0] = *reinterpret_cast<const U4*>(q);
            dst[u][1] = *reinterpret_cast<const U4*>(q + 8U);
        }
    };
    const auto publish_a = [&](unsigned buf) __attribute__((always_inline)) {
#pragma unroll
        for (unsigned j = 0; j < kAJ; ++j) {
            const unsigned h = tid + Shape::threads * j;
            if (h >= kAUnits) continue;
            U4 h0, h1;
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const Float4 f = ra[j][i];
                const std::uint32_t lo = ops::pack2<ops::Operand::bf16>(f[0], f[1]);
                const std::uint32_t hi = ops::pack2<ops::Operand::bf16>(f[2], f[3]);
                if (i < 2U) { h0[2U * i] = lo; h0[2U * i + 1U] = hi; }
                else { h1[2U * (i - 2U)] = lo; h1[2U * (i - 2U) + 1U] = hi; }
            }
            std::uint32_t* dst = &lds_a[buf][h / kU][8U * (h % kU)];
            *reinterpret_cast<U4*>(dst) = h0;
            *reinterpret_cast<U4*>(dst + 4U) = h1;
        }
    };

    const unsigned live = (rows + 15U) / 16U;  // live 16-row fragments (rows <= kRows)
    Float8 acc[RowTiles] = {};
    load_a(0U);
    load_b(0U, rb);
    unsigned buf = 0U;
    for (unsigned k0 = 0; k0 < K; k0 += Shape::stage_k, buf ^= 1U) {
        // Double buffer: the previous stage's barrier orders every read of this buffer (two stages ago) before
        // this write.
        publish_a(buf);
        __syncthreads();
        const bool more = k0 + Shape::stage_k < K;
        if (more) {
            load_a(k0 + Shape::stage_k);  // in flight across this stage's WMMAs
            load_b(k0 + Shape::stage_k, nb);
        }
#pragma unroll
        for (unsigned u = 0; u < kU; ++u) {
            if (k0 + 16U * u >= K) break;  // ascending K16 chain: the units past K are never multiplied
            const Frag fb{rb[u][0][0], rb[u][0][1], rb[u][0][2], rb[u][0][3],
                          rb[u][1][0], rb[u][1][1], rb[u][1][2], rb[u][1][3]};
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m) {
                if (m >= live) continue;
                const Frag fa = detail::fragment(&lds_a[buf][16U * m + c][8U * u]);
                acc[m] = ops::mma<ops::Operand::bf16>(
                    __builtin_bit_cast(ops::Frag, fa), __builtin_bit_cast(ops::Frag, fb), acc[m]);
            }
        }
        if (more) {
#pragma unroll
            for (unsigned u = 0; u < kU; ++u) {
                rb[u][0] = nb[u][0];
                rb[u][1] = nb[u][1];
            }
        }
    }
    // acc[m][j] -> row 16 m + 2 j + lane / 16, column 16 wave + c of the panel.
    if (col >= left) return;
    const RawStore store{projection.output + col0, projection.outputs, 0U};
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m)
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const unsigned r = 16U * m + 2U * j + (lane >> 4U);
            if (r >= rows) continue;
            const float sum = acc[m][j];
            store.put(0U, r, col, projection.round_bf16 ? round_stored<Round>(sum) : sum);
        }
}

// The projections on a BF16 operand image a16 ([rows][K] u16, K % kBK == 0, 16-byte aligned rows): every output has
// the bits bf16_projection_kernel stores for FP32 rows whose pack2<bf16> staging gives that image; half the A bytes.
template <unsigned Capacity, RoundStore Round>
__global__ __launch_bounds__(kThreads)
void bf16_projection_image_kernel(const std::uint16_t* a16, unsigned rows, unsigned K,
                                  Bf16ProjectionGroup<Capacity> group) {
    const Args p{nullptr, a16, K, 0U, nullptr, K, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    core<false, Capacity, false, true, Round>(p, lds, group);
}

// [forget, gain] (equal widths, FP32 sums) with the low-rank controller as epilogue: output[r][n] =
// controller_mix(current[r][n], message[r][n], forget sum, gain sum). The grid gives each CTA forget panel x (waves
// wn = 0) and gain panel x (wn = 1): first_panel[1] == grid x.
template <bool kHalfTail, unsigned Capacity>
__global__ __launch_bounds__(kThreads)
void bf16_controller_kernel(const float* a, unsigned rows, unsigned K, Bf16ProjectionGroup<Capacity> group,
                            ControllerRows gate) {
    const Args p{a, nullptr, K, 0U, nullptr, K, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    core<kHalfTail, Capacity, true>(p, lds, group, gate);
}

template <unsigned Capacity>
inline void gemm_bf16_controller(const float* a, unsigned rows, unsigned K, const Bf16ProjectionGroup<Capacity>& group,
                                 const ControllerRows& gate, hipStream_t stream) {
    const dim3 grid(group.first_panel[1], (rows + kBM - 1U) / kBM);
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_controller_kernel<false><<<grid, kThreads, 0, stream>>>(a, rows, K, group, gate));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_controller_kernel<true><<<grid, kThreads, 0, stream>>>(a, rows, K, group, gate));
}

template <RoundStore Round = RoundStore::incumbent, unsigned Capacity, class... Pitch>
inline void gemm_bf16_projections(const float* a, unsigned rows, unsigned K,
                                  const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream, Pitch... pitch) {
    const dim3 grid((group.first_panel[group.count] + 1U) / 2U, (rows + kBM - 1U) / kBM);
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_projection_kernel<false, Round><<<grid, kThreads, 0, stream>>>(a, rows, K, group, pitch...));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_projection_kernel<true, Round><<<grid, kThreads, 0, stream>>>(a, rows, K, group, pitch...));
}

template <RoundStore Round, unsigned Capacity>
inline hipError_t gemm_bf16_few_rows_projections(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                               const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    // The shared BF16 op admits the shape and pitch. This grid has one row tile and one CTA per weight panel.
    const dim3 grid(group.first_panel[group.count]);
    constexpr unsigned threads = Bf16FewRowsShape::threads;
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_few_rows_projection_kernel<false, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_few_rows_projection_kernel<true, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    return hipGetLastError();
}

template <RoundStore Round, unsigned Capacity>
inline hipError_t gemm_bf16_short_rows_projections(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                                  const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    const dim3 grid(group.first_panel[group.count]);
    constexpr unsigned threads = Bf16ShortRowsShape::threads;
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_short_rows_projection_kernel<false, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_short_rows_projection_kernel<true, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    return hipGetLastError();
}

// Same group and panels (kProjectionPanel) as gemm_bf16_few_rows_projections; rows <= Bf16Rows32Shape::rows.
template <RoundStore Round, unsigned Capacity>
inline hipError_t gemm_bf16_rows32_projections(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                              const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    if (rows == 0U || rows > Bf16Rows32Shape::rows) return hipErrorInvalidValue;
    const dim3 grid(group.first_panel[group.count]);
    constexpr unsigned threads = Bf16Rows32Shape::threads;
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_rows32_projection_kernel<false, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_rows32_projection_kernel<true, Round>
                                     <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
    return hipGetLastError();
}

template <unsigned RowTiles, RoundStore Round, unsigned Capacity>
inline void launch_bf16_register_rows(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                      const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    const dim3 grid(group.first_panel[group.count]);
    constexpr unsigned threads = Bf16RegisterRowsShape::threads;
    STRIX_HIP_LAUNCH(Rdna3Layout, bf16_register_rows_projection_kernel<RowTiles, Round>
                                 <<<grid, threads, 0, stream>>>(a, rows, K, w_ld, group));
}

// Group built with panels of Bf16RegisterRowsShape::panel columns; rows <= Bf16RegisterRowsShape::rows, K % 16 == 0.
// The row-tile count only sizes the CTA (fragments past `rows` are skipped): every row count stores the same bits.
template <RoundStore Round, unsigned Capacity>
inline hipError_t gemm_bf16_register_rows_projections(const float* a, unsigned rows, unsigned K, std::size_t w_ld,
                                                     const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    if (rows == 0U || rows > Bf16RegisterRowsShape::rows || K == 0U || K % 16U != 0U) return hipErrorInvalidValue;
    if (rows <= 16U) launch_bf16_register_rows<1U, Round>(a, rows, K, w_ld, group, stream);
    else if (rows <= 32U) launch_bf16_register_rows<2U, Round>(a, rows, K, w_ld, group, stream);
    else launch_bf16_register_rows<4U, Round>(a, rows, K, w_ld, group, stream);
    return hipGetLastError();
}

template <RoundStore Round, unsigned Capacity>
inline void gemm_bf16_compact_projections(const float* a, unsigned rows, unsigned K,
                                         const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    using Shape = Bf16TileShape<true>;
    const dim3 grid(group.count, (rows + Shape::rows - 1U) / Shape::rows);
    if (K % kBK == 0U)
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_compact_projection_kernel<false, Round><<<grid, Shape::threads, 0, stream>>>(a, rows, K, group));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, bf16_compact_projection_kernel<true, Round><<<grid, Shape::threads, 0, stream>>>(a, rows, K, group));
}

// gemm_bf16_projections on a BF16 operand image (bf16_projection_image_kernel); the caller admits K % kBK == 0.
template <RoundStore Round = RoundStore::incumbent, unsigned Capacity>
inline void gemm_bf16_projections_image(const std::uint16_t* a16, unsigned rows, unsigned K,
                                        const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream) {
    const dim3 grid((group.first_panel[group.count] + 1U) / 2U, (rows + kBM - 1U) / kBM);
    STRIX_HIP_LAUNCH(Rdna3Layout, bf16_projection_image_kernel<Capacity, Round><<<grid, kThreads, 0, stream>>>(a16, rows, K, group));
}

template <unsigned Capacity>
__global__ __launch_bounds__(kThreads)
void q8_weight_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes,
                          Q8WeightProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_row_bytes, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    q8_core(p, lds, group);
}

template <unsigned Capacity>
inline hipError_t gemm_q8_weight_projections(const float* a, unsigned rows, unsigned K,
                                      const Q8WeightProjectionGroup<Capacity>& group, hipStream_t stream) {
    static_assert(Capacity <= 32U);  // The total panel count fits unsigned.
    const dim3 grid((group.first_panel[group.count] + 1U) / 2U, (rows + kBM - 1U) / kBM);
    const auto w_row_bytes = static_cast<std::size_t>(weight::Q8Storage::row_bytes(K));
    STRIX_HIP_LAUNCH(Rdna3Layout, q8_weight_projection_kernel<Capacity><<<grid, kThreads, 0, stream>>>(a, rows, K, w_row_bytes, group));
    return hipGetLastError();
}

// Low-bit resident projections (q4_g64 / q6_g64) on the same tile: the Q8_0 projection core with the low-bit staging
// trait: integer codes as the FP16 operand, one WMMA chain per K64 group from +0, acc = fma(group sum, float(d), acc)
// (the small-M schedule's arithmetic, f16_tile_gemm_small.hpp; FAST). K % 128 == 0 (whole superblocks).
// Policy folded (a FAST / TURBO candidate value, core/lowbit_f16_staging.hpp): fp16(code x d) operands, one WMMA chain.
template <unsigned Capacity, class LowBit, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
__global__ __launch_bounds__(kThreads)
void lowbit_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes,
                              Q8WeightProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_row_bytes, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    q8_core<Capacity, lowbit_f16::LowBitF16Staging<LowBit, Policy>>(p, lds, group);
}

template <class LowBit, unsigned Capacity, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
inline hipError_t gemm_lowbit_projections(const float* a, unsigned rows, unsigned K,
                                          const Q8WeightProjectionGroup<Capacity>& group, hipStream_t stream) {
    static_assert(Capacity <= 32U);  // The total panel count fits unsigned.
    const dim3 grid((group.first_panel[group.count] + 1U) / 2U, (rows + kBM - 1U) / kBM);
    const auto w_row_bytes = static_cast<std::size_t>(LowBit::row_bytes(K));
    STRIX_HIP_LAUNCH(Rdna3Layout, lowbit_projection_kernel<Capacity, LowBit, Policy>
                                  <<<grid, kThreads, 0, stream>>>(a, rows, K, w_row_bytes, group));
    return hipGetLastError();
}

template <Layout L, class Store, bool kA16 = false>
__global__ __launch_bounds__(kThreads) void gemm_kernel(Args p, Store store) {
    __shared__ Storage lds;
    core<L, Store, kA16>(p, lds, store);
}

// Packed BF16 batches supply the operand and row strides for each descriptor.
// The binding may decline a descriptor before any LDS barrier is reached.
// Grid y = row slices of Sched::kRows rows: a descriptor tile taller than the CTA is covered by several CTAs (each a
// 16-aligned row range of the same tile, so the bits do not change); a slice past the tile's rows leaves before any barrier.
template <class Binding, class Sched>
__device__ __forceinline__ void run_packed_tile(const typename Binding::Args& descriptors, unsigned index,
                                                typename Sched::Storage& lds) {
    const auto tile = Binding::bind(descriptors, index);
    if (blockIdx.y != 0U && blockIdx.y * Sched::kRows >= tile.shape.rows) return;
    if constexpr (requires { tile.rows; }) {  // the binding maps its A rows (MappedRows)
        if constexpr (requires { tile.pair; })
            core<Layout::NK, typename Binding::Store, true, decltype(tile.weights), decltype(tile.pair), MappedRows,
                 Sched>(tile.shape, lds, tile.store, tile.weights, tile.pair, tile.rows);
        else
            core<Layout::NK, typename Binding::Store, true, decltype(tile.weights), UnpairedColumns, MappedRows, Sched>(
                tile.shape, lds, tile.store, tile.weights, UnpairedColumns{}, tile.rows);
    } else if constexpr (requires { tile.pair; }) {
        core<Layout::NK, typename Binding::Store, true, decltype(tile.weights), decltype(tile.pair), DirectRows, Sched>(
            tile.shape, lds, tile.store, tile.weights, tile.pair);
    } else {
        core<Layout::NK, typename Binding::Store, true, decltype(tile.weights), UnpairedColumns, DirectRows, Sched>(
            tile.shape, lds, tile.store, tile.weights);
    }
}

template <class Binding, class Sched = IncumbentSchedule>
__global__ __launch_bounds__(Sched::kThreads) void gemm_kernel(typename Binding::Args descriptors) {
    if (!Binding::active(descriptors, blockIdx.z)) return;
    __shared__ typename Sched::Storage lds;
    run_packed_tile<Binding, Sched>(descriptors, blockIdx.z, lds);
}

// The device count comes from a stream-ordered producer. Each CTA owns the
// same column panel and row slice for every tile assigned to its z lane.
template <class Binding, class Sched>
__global__ __launch_bounds__(Sched::kThreads) void gemm_bounded_kernel(typename Binding::Args descriptors, unsigned bound) {
    __shared__ typename Sched::Storage lds;
    for (unsigned tile = blockIdx.z; tile < bound && Binding::active(descriptors, tile); tile += gridDim.z) {
        run_packed_tile<Binding, Sched>(descriptors, tile, lds);
        __syncthreads();  // all waves have finished reading LDS before the next tile reuses it
    }
}

// inputs / outputs: K and N of every descriptor; a shape the schedule does not take (Sched::admits, e.g. K = 96 under a
// K64 stage) is refused before the grid. row_slices: grid y (grouped_microscaled::tile_row_slices of the largest tile
// rows and Sched::kRows); 1 when every tile fits one CTA. DeviceTiles binds stream-produced descriptors with
// descriptor-local inputs and outputs (zero batch strides), so a physical z lane may compute multiple logical tiles.
template <class Binding, class Sched = IncumbentSchedule, bool DeviceTiles = false>
inline hipError_t gemm_packed_bf16(const typename Binding::Args& descriptors, unsigned inputs, unsigned outputs,
                                  unsigned count, hipStream_t stream, unsigned row_slices = 1U,
                                  unsigned grid_tiles = 0U) {
    if (!Sched::admits(inputs, outputs) || count == 0U || count > 65535U || row_slices == 0U || row_slices > 65535U)
        return hipErrorInvalidValue;
    if constexpr (DeviceTiles) {
        if (grid_tiles != 0U && grid_tiles < count) {
            const dim3 grid(outputs / kBN, row_slices, grid_tiles);
            STRIX_HIP_LAUNCH(Rdna3Layout, gemm_bounded_kernel<Binding, Sched>
                <<<grid, Sched::kThreads, 0, stream>>>(descriptors, count));
            return hipGetLastError();
        }
    }
    const dim3 grid(outputs / kBN, row_slices, count);
    STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<Binding, Sched><<<grid, Sched::kThreads, 0, stream>>>(descriptors));
    return hipGetLastError();
}

// BF16 weight rows [outputs][w_ld] as an operand of the packed-operand core: a 16-value tile is 32 bytes of one row and
// decoding is the identity. With a BF16 operand image for A the core computes what bf16_projection_kernel computes for
// the FP32 rows the image stands for (same pack2<bf16> operands, one K16 chain from +0 per output) under any schedule.
struct Bf16RowsOperand {
    static constexpr bool kNvfp4 = false;
    const std::uint16_t* weights;
    std::size_t w_ld;
    struct Tile16 {
        U4 low, high;
    };
    template <bool>
    __device__ __forceinline__ Tile16 load_tile16(unsigned column, unsigned k) const {
        const auto* tile = reinterpret_cast<const U4*>(weights + std::size_t{column} * w_ld + k);
        return {tile[0], tile[1]};
    }
    __device__ __forceinline__ void decode_bf16(const Tile16& tile, std::uint32_t (&out)[8]) const {
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            out[i] = tile.low[i];
            out[4U + i] = tile.high[i];
        }
    }
};

// A projection group on a BF16 operand image ([rows][K] u16) through the packed-operand core: grid z = projection, x =
// 128-column tile (a tile past its projection's outputs leaves before any barrier), y = row slices of the schedule.
// Every output has the bits bf16_projection_image_kernel stores (same Round), round_bf16 included.
template <unsigned Capacity, RoundStore Round = RoundStore::incumbent>
struct Bf16ImageProjections {
    struct Args {
        const std::uint16_t* a16;
        std::size_t w_ld;
        unsigned rows, K;
        Bf16ProjectionGroup<Capacity> group;
    };
    struct Store {
        float* y;
        std::size_t y_row;
        bool round_bf16;
        __device__ __forceinline__ void put(unsigned, unsigned r, unsigned n, float v) const {
            y[std::size_t{r} * y_row + n] = round_bf16 ? round_stored<Round>(v) : v;
        }
    };
    struct Tile {
        f16_tile_gemm::Args shape;
        Store store;
        Bf16RowsOperand weights;
    };

    __device__ static __forceinline__ bool active(const Args& args, unsigned z) {
        return z < args.group.count && blockIdx.x * kBN < args.group.projections[z].outputs;
    }
    __device__ static __forceinline__ Tile bind(const Args& args, unsigned z) {
        const auto& projection = args.group.projections[z];
        f16_tile_gemm::Args shape{};
        shape.a16 = args.a16;
        shape.a_row = args.K;
        shape.rows = args.rows;
        shape.K = args.K;
        shape.N = projection.outputs;
        return {shape, {projection.output, projection.outputs, projection.round_bf16}, {projection.weights, args.w_ld}};
    }
};

// Schedule of image projections at prefill heights: 128 x 128 CTA, K64 stage (same bits as every schedule).
using ImageProjectionSchedule = TileSchedule<2, 4, 64>;

// Shapes the packed image route takes: K a multiple of the K64 stage and whole 128-column tiles in every projection.
template <unsigned Capacity>
constexpr bool admits_packed_image_projections(unsigned K, const Bf16ProjectionGroup<Capacity>& group) {
    if (group.count == 0U || !ImageProjectionSchedule::admits(K, kBN)) return false;
    for (unsigned p = 0; p < group.count; ++p)
        if (group.projections[p].outputs == 0U || group.projections[p].outputs % kBN != 0U) return false;
    return true;
}

// gemm_bf16_projections_image through the packed-operand core under ImageProjectionSchedule. Every weight row of the
// group starts w_ld elements after the previous one (0 = K, contiguous); a pitched row (w_ld > K, w_ld % 8 == 0 so each
// 16-value tile stays one 32-byte load) changes only the addresses, not the operands or the chain.
template <RoundStore Round = RoundStore::incumbent, unsigned Capacity>
inline hipError_t gemm_bf16_projections_image_packed(const std::uint16_t* a16, unsigned rows, unsigned K,
                                                     const Bf16ProjectionGroup<Capacity>& group, hipStream_t stream,
                                                     std::size_t w_ld = 0U) {
    if (w_ld == 0U) w_ld = K;
    if (rows == 0U || !admits_packed_image_projections(K, group) || w_ld < K || w_ld % 8U != 0U)
        return hipErrorInvalidValue;
    unsigned outputs = 0U;
    for (unsigned p = 0; p < group.count; ++p) {
        // Every weight row address (outputs x w_ld elements) stays representable.
        if (group.projections[p].outputs > SIZE_MAX / sizeof(std::uint16_t) / w_ld) return hipErrorInvalidValue;
        outputs = std::max(outputs, group.projections[p].outputs);
    }
    using Binding = Bf16ImageProjections<Capacity, Round>;
    const typename Binding::Args args{a16, w_ld, rows, K, group};
    // Row slices in a wide type: the launch check below sees the true count, never a wrapped one.
    const std::uint64_t slices =
        (std::uint64_t{rows} + ImageProjectionSchedule::kRows - 1U) / ImageProjectionSchedule::kRows;
    if (slices > 65535U) return hipErrorInvalidValue;
    return gemm_packed_bf16<Binding, ImageProjectionSchedule>(args, K, outputs, group.count, stream,
                                                              static_cast<unsigned>(slices));
}

inline dim3 grid(const Args& p) {
    const unsigned rb = (p.rows + kBM - 1U) / kBM;
    if (p.order == 2U) return dim3(p.N / kBN * p.group, rb, p.batches / p.group);
    return p.order == 1U ? dim3(p.N / kBN, p.batches, rb) : dim3(p.N / kBN, rb, p.batches);
}

template <Layout L, class Store> inline void gemm(const Args& p, const Store& store, hipStream_t s) {
    if (p.a16 != nullptr) STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<L, Store, true><<<grid(p), kThreads, 0, s>>>(p, store));
    else STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<L, Store><<<grid(p), kThreads, 0, s>>>(p, store));
}
template <Layout L> inline void gemm(const Args& p, hipStream_t s) { gemm<L>(p, RawStore{p.y, p.y_row, p.y_batch}, s); }
// Bf16Store into y's memory (the u16 image occupies its first half; same element strides).
template <Layout L> inline void gemm_bf16(const Args& p, hipStream_t s) {
    gemm<L>(p, Bf16Store{reinterpret_cast<std::uint16_t*>(p.y), p.y_row, p.y_batch}, s);
}

#endif  // defined(__HIPCC__): Args and fits also support host admission tests.

}  // namespace strix::core::f16_tile_gemm
