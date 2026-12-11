#pragma once

#include "moe_core/expert_batch_decode_plan.hpp"
#include "moe_core/hip_expert_tile_plan.hpp"
#include "moe_core/microscaled_r1.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <bit>
#include <optional>
#include <span>

namespace strix::moe_core::microscaled_r1 {

inline constexpr unsigned kGroupedGateRows = 16U;
inline constexpr unsigned kGroupedDownRows = 4U;

struct ExpertBatchDecodeWorkspace {
    std::size_t activations;
    // Disjoint device scratch, borrowed from the grouped prefill workspace.
    std::span<unsigned> routes;
    std::span<float> projections;
};

template<packed::MatrixFormat Format, unsigned TopK>
inline bool fits_expert_batch_decode(const Args& args, unsigned rows, std::size_t activations) {
    constexpr auto geometry = kGeometry;
    return rows >= 2U && rows <= exec::kCohortTableMaxRows && fits<Format, TopK>(args) &&
           args.experts <= r1_route::kMaxUnionExperts &&
           std::uint64_t{rows} * TopK <= activations / args.intermediate &&
           gate_grid_launchable(args.intermediate, rows, TopK, geometry.gate_columns, kBlockThreads,
                                kBackendGridLimits) &&
           down_grid_launchable(args.hidden, expert_batch_decode::slices(rows, kGroupedDownRows), geometry.down_columns,
                                kBlockThreads, kBackendGridLimits);
}

namespace detail {

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

template<bool SmallUnion>
inline constexpr unsigned kStagedDecodeWaves =
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    SmallUnion ? kCudaSmallUnionWarps : kWavesPerBlock;
#else
    kWavesPerBlock;
#endif

// Each band addresses its part of the one activation image shared by both grids.
template<unsigned TopK>
__device__ __forceinline__ Args grouped_row_band(const Args& args, unsigned first) {
    auto band = rows_chunk<TopK>(args, first);
    band.activation += row_offsets<TopK>(first, args.hidden, args.intermediate).activation;
    return band;
}

// The first live assignment for an expert owns its gate work within the band.
// Each wave ballots a coalesced piece of the routed rows, including replayed
// duplicate slots. No descriptor has to survive this launch.
template<packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
__global__ __launch_bounds__(kThreads) void gate_expert_batch_decode(Args args, unsigned rows) {
    enter<Entry>();
    constexpr unsigned assignments = kGroupedGateRows * TopK;
    constexpr unsigned words = (assignments + kWarp - 1U) / kWarp;
    const unsigned first = blockIdx.y / assignments * kGroupedGateRows;
    const unsigned anchor = blockIdx.y % assignments;
    args = grouped_row_band<TopK>(args, first);
    const unsigned live = min(rows - first, kGroupedGateRows) * TopK;
    const unsigned expert = args.ids[anchor];
    if (expert >= args.experts || (args.failure && args.failure[anchor / TopK] != 0U)) return;

    __shared__ unsigned matches[words];
    const unsigned lane = threadIdx.x % kWarp;
    for (unsigned word = threadIdx.x / kWarp; word < words; word += kWarps) {
        const unsigned a = word * kWarp + lane;
        const unsigned bits = wave_ballot(a < live && args.ids[a] == expert &&
                                          (!args.failure || args.failure[a / TopK] == 0U));
        if (lane == 0U) matches[word] = bits;
    }
    __syncthreads();

    const unsigned anchor_word = anchor / kWarp;
    for (unsigned word = 0; word < anchor_word; ++word)
        if (matches[word] != 0U) return;
    if ((matches[anchor_word] & ((1U << (anchor % kWarp)) - 1U)) != 0U) return;

    unsigned mask[words];
#pragma unroll
    for (unsigned word = 0; word < words; ++word) mask[word] = matches[word];
    constexpr unsigned columns = kGeometry.gate_columns;
    if (union_assignment_count(mask) <= 2U)
        gate_up_union_expert<Format, TopK, columns, 2U, false>(args, expert, mask);
    else
        gate_up_union_expert<Format, TopK, columns, 4U, false>(args, expert, mask);
}

template<packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
__global__ __launch_bounds__(kThreads) void down_expert_batch_decode(Args args, unsigned rows) {
    enter<Entry>();
    const unsigned first = blockIdx.y * kGroupedDownRows;
    const auto band = grouped_row_band<TopK>(args, first);
    down_union_body<Format, TopK, kGroupedDownRows, kGeometry.down_columns, true>(
        band, min(rows - first, kGroupedDownRows), nullptr);
}

// Down projections scale over expert tiles and columns independently; the
// combine reads one BF16 projection per assignment in stable expert order.
// Non-power-of-two gate routes need more registers to recover input rows.
template<unsigned TopK, bool SmallUnion = false>
inline constexpr Geometry kStagedDecodeGeometry =
#if defined(__HIPCC__)
    {1U, 2U};
#elif defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    SmallUnion ? kCudaSmallUnionGeometry : Geometry{std::has_single_bit(TopK) ? 2U : 1U, 2U};
#else
    {std::has_single_bit(TopK) ? 2U : 1U, 2U};
#endif

struct TileAssignments {
    const unsigned* slots;
    unsigned remaining;

    __device__ unsigned size() const { return remaining; }

    template<unsigned Inputs>
    __device__ unsigned take(unsigned (&taken)[Inputs]) {
        const unsigned count = min(remaining, Inputs);
#pragma unroll
        for (unsigned i = 0U; i < Inputs; ++i)
            taken[i] = i < count ? slots[i] : 0U;
        slots += count;
        remaining -= count;
        return count;
    }
};

#if defined(__HIPCC__)
struct HipCompactExpertRows {
    unsigned lane;
    unsigned rows;
    const unsigned* assignments;

    __device__ __forceinline__ HipCompactExpertRows(const unsigned* slots, unsigned count)
        : lane(threadIdx.x % kWarp), rows((1U << count) - 1U), assignments(slots) {}

    __device__ __forceinline__ unsigned slots_for(unsigned row) const { return assignments[row]; }
};

template <unsigned TopK, unsigned PanelRows>
__device__ __forceinline__ void project_compact_nvfp4_gate(Args args, expert_batch_decode::Tile tile) {
    constexpr auto format = packed::MatrixFormat::nvfp4;
    const unsigned wave = threadIdx.x / kWarp;
    const unsigned col = gate_first_column(blockIdx.x, wave, 1U);
    if (col >= args.intermediate) return;
    __shared__ float partial[PanelRows][kThreads];
    __shared__ float gate[PanelRows][kWarps];
    const auto& matrix = args.matrices[tile.expert].gate_up;
    const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
    for (unsigned first = 0; first < tile.count; first += PanelRows) {
        const HipCompactExpertRows routed{tile.slots + first, min(PanelRows, tile.count - first)};
        const auto input = [&](unsigned row) {
            return args.input + std::size_t{routed.slots_for(row) / TopK} * args.hidden;
        };
        project_hip_whole_expert<format>(matrix, col, args.hidden, routed, partial, input, args.canonical_lanes,
            [&](unsigned row, unsigned, float sum) { gate[row][wave] = sum; });
        project_hip_whole_expert<format>(matrix, col + args.intermediate, args.hidden, routed, partial, input,
            args.canonical_lanes, [&](unsigned row, unsigned assignment, float up) {
                const auto encoded = args.activation_form == expert_activation::Form::gelu_tanh
                    ? expert_activation::encode<expert_activation::Form::gelu_tanh, activation::DeviceMath>(
                          gate[row][wave], up, 0.0F, 0.0F)
                    : activation::activate_bf16(swiglu, gate[row][wave], up);
                args.activation[std::size_t{assignment} * args.intermediate + col] = encoded;
            });
    }
}
#endif

inline constexpr unsigned kStagedCombineThreads = 128U;

// The compact plan is reused across columns and projections. A tile owns its
// expert's assignments even when they came from different row bands.
template<packed::MatrixFormat Format, unsigned TopK, bool Gate, unsigned FixedRows = 0U,
         bool SmallUnion = false, class Entry = EntryComplete>
__global__ __launch_bounds__(kStagedDecodeWaves<SmallUnion> * kWarp)
void project_decode_tiles(Args args, expert_batch_decode::CompactOutput plan, std::uint16_t* projections) {
    enter<Entry>();
    const auto tile = expert_batch_decode::tile(plan, blockIdx.y);
    if (tile.count == 0U) return;
#if defined(__HIPCC__)
    if constexpr (Format == packed::MatrixFormat::nvfp4 && Gate && FixedRows != 0U) {
        constexpr unsigned panel_rows = FixedRows * 4U;
        static_assert(panel_rows <= expert_batch_decode::kTileAssignments && panel_rows < kWarp);
        project_compact_nvfp4_gate<TopK, panel_rows>(args, tile);
        return;
    }
#endif
    constexpr auto geometry = kStagedDecodeGeometry<TopK, SmallUnion>;
    constexpr unsigned waves = kStagedDecodeWaves<SmallUnion>;
    const TileAssignments assignments{tile.slots, tile.count};
    const auto project = [&]<unsigned Inputs>() {
        constexpr bool stage_weights = SmallUnion && Inputs == 4U;
        if constexpr (Gate) {
            project_grouped_gate_up<Format, TopK, geometry.gate_columns, Inputs, stage_weights, waves, false>(
                args, tile.expert, assignments);
        } else {
            constexpr unsigned columns = geometry.down_columns;
            const unsigned col = gate_first_column(blockIdx.x, threadIdx.x / kWarp, columns, waves);
            if (col >= args.hidden) return;
            const unsigned span = args.hidden - col;
            const unsigned live = span < columns ? span : columns;  // no int min() overload under -Wsign-conversion
            project_grouped_down<Format, columns, Inputs, stage_weights, false>(
                args, tile.expert, col, live, threadIdx.x % kWarp, assignments,
                [&](unsigned assignment, const float (&values)[columns]) {
                    auto* dst = projections + std::size_t{assignment} * args.hidden + col;
#pragma unroll
                    for (unsigned i = 0U; i < columns; ++i)
                        if (i < live) dst[i] = scalar::bf16_encode(values[i]);
                });
        }
    };
    if constexpr (FixedRows != 0U) {
        project.template operator()<FixedRows>();
    } else
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if constexpr (SmallUnion) {
        // The large fanout arm stages weight codes once and reuses them
        // across four-input passes. Keep the singleton and pair in registers.
        if (tile.count == 1U) return project.template operator()<1U>();
        if (tile.count == 2U) return project.template operator()<2U>();
        return project.template operator()<4U>();
    } else if constexpr (Format == packed::MatrixFormat::nvfp4) {
        switch (expert_batch_decode::nvfp4_register_rows(tile.count)) {
        case 1U: return project.template operator()<1U>();
        case 2U: return project.template operator()<2U>();
        case 4U: return project.template operator()<4U>();
        case 8U: return project.template operator()<8U>();
        default: return;
        }
    } else
#endif
    {
        if (tile.count <= 2U) project.template operator()<2U>();
        else project.template operator()<4U>();
    }
}

#if defined(__HIPCC__)
// Four waves keep a 48-row tile within the same LDS range as the staged
// gate/up launcher. A wave holds B across all of this expert's assignments.
inline constexpr unsigned kWholeTileWaves = 4U;
inline constexpr unsigned kWholeTileThreads = kWholeTileWaves * kWarp;
inline constexpr unsigned kWholeTileMaxRows = expert_batch_decode::kExpertTileHeights.back();
inline constexpr std::size_t kWholeTileSlotBytes = kWholeTileMaxRows * sizeof(unsigned);
inline constexpr std::size_t kWholeTileGateRowBytes = (kWholeTileThreads + kWholeTileWaves) * sizeof(float);
inline constexpr std::size_t kWholeTileDownRowBytes = kWholeTileThreads * sizeof(float);

inline unsigned whole_tile_rows(unsigned rows) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= r1_rows_tiles::ordinals) return 0U;
    const auto budget = rows_device_key(device).shared_per_block;
    if (budget <= kWholeTileSlotBytes) return 0U;
    return expert_batch_decode::budgeted_tile_rows(rows, kWholeTileGateRowBytes, budget - kWholeTileSlotBytes);
}

constexpr unsigned whole_tile_columns(unsigned columns) {
    return expert_batch_decode::slices(columns, kWholeTileWaves);
}

template<packed::MatrixFormat Format, unsigned TopK, bool Gate>
__global__ __launch_bounds__(kWholeTileThreads)
void project_whole_decode_tile(Args args, expert_batch_decode::CompactOutput plan, std::uint16_t* projections) {
    const auto tile = expert_batch_decode::tile(plan, blockIdx.y);
    if (tile.count == 0U) return;

    __shared__ unsigned assignments[kWholeTileMaxRows];
    const unsigned tid = threadIdx.x;
    if (tid < tile.count) assignments[tid] = tile.slots[tid];
    __syncthreads();
    const unsigned wave = tid / kWarp;
    const unsigned lane = tid % kWarp;
    const unsigned col = blockIdx.x * kWholeTileWaves + wave;
    if (col >= (Gate ? args.intermediate : args.hidden)) return;

    extern __shared__ float whole_tile_scratch[];
    auto* partial = reinterpret_cast<float (*)[kWholeTileThreads]>(whole_tile_scratch);
    const auto each_row = [&](const auto& operation) {
        for (unsigned r = 0; r < tile.count; ++r) operation(r);
    };
    const auto& matrices = args.matrices[tile.expert];
    if constexpr (Gate) {
        auto* gate = reinterpret_cast<float (*)[kWholeTileWaves]>(partial + plan.tile_rows);
        const auto input = [&](unsigned r) {
            return args.input + std::size_t{assignments[r] / TopK} * args.hidden;
        };
        project_hip_expert_rows<Format>(matrices.gate_up, col, args.hidden, lane, partial, each_row, input,
            [&](unsigned r, float sum) { if (lane == 0U) gate[r][wave] = sum; }, args.canonical_lanes);
        const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
        project_hip_expert_rows<Format>(matrices.gate_up, col + args.intermediate, args.hidden, lane, partial,
            each_row, input, [&](unsigned r, float up) {
                if (lane != 0U) return;
                const float g = gate[r][wave];
                const auto encoded = args.activation_form == expert_activation::Form::gelu_tanh
                    ? expert_activation::encode<expert_activation::Form::gelu_tanh, activation::DeviceMath>(
                          g, up, 0.0F, 0.0F)
                    : activation::activate_bf16(swiglu, g, up);
                args.activation[std::size_t{assignments[r]} * args.intermediate + col] = encoded;
            }, args.canonical_lanes);
    } else {
        const auto input = [&](unsigned r) {
            return args.activation + std::size_t{assignments[r]} * args.intermediate;
        };
        project_hip_expert_rows<Format>(matrices.down, col, args.intermediate, lane, partial, each_row, input,
            [&](unsigned r, float sum) {
                if (lane == 0U) projections[std::size_t{assignments[r]} * args.hidden + col] = scalar::bf16_encode(sum);
            }, args.canonical_lanes);
    }
}
#endif

template<unsigned TopK, class Entry = EntryComplete>
__global__ __launch_bounds__(kStagedCombineThreads)
void combine_decode_tiles(Args args, const std::uint16_t* projections) {
    enter<Entry>();
    const unsigned row = blockIdx.y;
    if (args.failure && args.failure[row] != 0U) return;
    const auto row_args = rows_chunk<TopK>(args, row);
    __shared__ unsigned slots[TopK], valid;
    __shared__ float weights[TopK];
    const unsigned slot = threadIdx.x;
    if (slot < TopK) {
        const auto expert = row_args.ids[slot];
        const auto rank = StableExpertRank{}.template position<TopK>(row_args, slot, expert);
        slots[rank] = slot;
        weights[rank] = row_args.weights[slot];
        if (rank == TopK - 1U) valid = expert < args.experts;
    }
    __syncthreads();
    const auto col = std::size_t{blockIdx.x} * kStagedCombineThreads + threadIdx.x;
    if (valid == 0U || col >= args.hidden) return;
    const auto* src = projections + std::size_t{row} * TopK * args.hidden + col;
    float result = 0.0F;
#pragma unroll
    for (unsigned rank = 0U; rank < TopK; ++rank) {
        const auto code = src[std::size_t{slots[rank]} * args.hidden];
        result = __fadd_rn(result, __fmul_rn(weights[rank], scalar::u2f(std::uint32_t{code} << 16U)));
    }
    row_args.output[col] = combine::rounded_bf16<false>(result);
}

#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
template<unsigned Experts, unsigned Threads, class Entry>
__global__ __launch_bounds__(Threads)
void compact_small_decode(expert_batch_decode::CompactRoutes routes, expert_batch_decode::CompactOutput output) {
    enter<Entry>();
    expert_batch_decode::build_compact<Experts, Threads>(routes, output);
}
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace detail

template<packed::MatrixFormat Format, unsigned TopK>
inline VerifyUnionError launch_expert_batch_decode(const Args& args, unsigned rows, std::size_t activations,
                                              VerifyUnionStream stream) {
    if (!fits_expert_batch_decode<Format, TopK>(args, rows, activations)) return kVerifyUnionInvalid;
    constexpr auto geometry = kGeometry;
    constexpr auto threads = detail::kThreads;
    const auto gate = dim3(gate_blocks(args.intermediate, geometry.gate_columns), rows * TopK);
    const auto down = dim3(down_blocks(args.hidden, geometry.down_columns),
                           expert_batch_decode::slices(rows, kGroupedDownRows));
#if defined(__HIPCC__)
    const unsigned gate_stage =
        std::max(union_stage_bytes<Format, 2U>(args.hidden), union_stage_bytes<Format, 4U>(args.hidden));
    detail::gate_expert_batch_decode<Format, TopK><<<gate, threads, gate_stage, stream>>>(args, rows);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::down_expert_batch_decode<Format, TopK><<<down, threads, 0U, stream>>>(args, rows);
    return verify_union_last_error();
#else
    namespace step = cuda_core::resident_tail;
    if (const auto status = step::launch_variants(detail::gate_expert_batch_decode<Format, TopK, EntryComplete>,
                                                 detail::gate_expert_batch_decode<Format, TopK, EntryPdl>,
                                                 gate, threads, 0U, stream, args, rows);
        status != cudaSuccess) return status;
    return step::launch_variants(
        detail::down_expert_batch_decode<Format, TopK, EntryComplete>, detail::down_expert_batch_decode<Format, TopK, EntryPdl>,
        down, threads, 0U, stream, args, rows);
#endif
}

#if defined(__HIPCC__)
template<packed::MatrixFormat Format, unsigned Experts, unsigned TopK>
[[nodiscard]] inline std::optional<VerifyUnionError> try_launch_whole_decode_tiles(
    const Args& args, unsigned rows, const ExpertBatchDecodeWorkspace& scratch, VerifyUnionStream stream) {
    if (rows <= expert_batch_decode::kTileAssignments || args.experts != Experts ||
        !fits_expert_batch_decode<Format, TopK>(args, rows, scratch.activations)) return std::nullopt;
    const unsigned height = detail::whole_tile_rows(rows);
    if (height == 0U) return std::nullopt;

    const auto tiles = expert_batch_decode::tile_capacity(rows, TopK, Experts, height);
    const auto gate_x = detail::whole_tile_columns(args.intermediate);
    const auto down_x = detail::whole_tile_columns(args.hidden);
    constexpr auto threads = detail::kWholeTileThreads;
    constexpr auto combine_threads = detail::kStagedCombineThreads;
    const auto combine_x = expert_batch_decode::slices(args.hidden, combine_threads);
    if (scratch.routes.size_bytes() < expert_batch_decode::compact_tile_bytes(rows, TopK, Experts, height) ||
        std::uint64_t{rows} * TopK > scratch.projections.size_bytes() / sizeof(std::uint16_t) / args.hidden ||
        !grid_launchable(gate_x, tiles, threads, kBackendGridLimits) ||
        !grid_launchable(down_x, tiles, threads, kBackendGridLimits) ||
        !grid_launchable(combine_x, rows, combine_threads, kBackendGridLimits)) return std::nullopt;

    auto plan = expert_batch_decode::compact_tile_output(scratch.routes.data(), rows, TopK, Experts, height);
    plan.local_slots = false;
    const expert_batch_decode::CompactRoutes whole_routes{args.ids, args.failure, rows * TopK, TopK, 0U, Experts};
    // Shared expert_tile_plan at the same height: identical compact tables (bit-exact).
    if (const auto status = hip_expert_tiles::selected() && hip_expert_tiles::fits<Experts>(rows, TopK, height)
            ? hip_expert_tiles::enqueue<Experts>(whole_routes, plan, rows, stream)
            : expert_batch_decode::enqueue_compact<Experts>(whole_routes, plan, stream);
        status != kVerifyUnionSuccess) return status;

    auto* projections = reinterpret_cast<std::uint16_t*>(scratch.projections.data());
    detail::project_whole_decode_tile<Format, TopK, true><<<dim3(gate_x, tiles), threads,
        height * detail::kWholeTileGateRowBytes, stream>>>(args, plan, projections);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::project_whole_decode_tile<Format, TopK, false><<<dim3(down_x, tiles), threads,
        height * detail::kWholeTileDownRowBytes, stream>>>(args, plan, projections);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::combine_decode_tiles<TopK><<<dim3(combine_x, rows), combine_threads, 0U, stream>>>(args, projections);
    return verify_union_last_error();
}
#endif

template<packed::MatrixFormat Format, unsigned Experts, unsigned TopK, bool SmallUnion = false>
[[nodiscard]] inline std::optional<VerifyUnionError> try_launch_staged_expert_batch_decode(
    const Args& args, unsigned rows, const ExpertBatchDecodeWorkspace& scratch, VerifyUnionStream stream) {
    if (args.experts != Experts || !fits_expert_batch_decode<Format, TopK>(args, rows, scratch.activations))
        return std::nullopt;
    // A checked route has at most one assignment per expert per row. Keep
    // replayed duplicate slots on the same descriptor as well.
    const unsigned height = SmallUnion ? rows * TopK : expert_batch_decode::kTileAssignments;
    const auto tiles = expert_batch_decode::tile_capacity(rows, TopK, Experts, height);
    constexpr auto geometry = detail::kStagedDecodeGeometry<TopK, SmallUnion>;
    constexpr unsigned waves = detail::kStagedDecodeWaves<SmallUnion>;
    constexpr unsigned threads = waves * detail::kWarp;
    const auto gate_x = gate_blocks(args.intermediate, geometry.gate_columns, waves);
    const auto down_x = gate_blocks(args.hidden, geometry.down_columns, waves);
    constexpr auto combine_threads = detail::kStagedCombineThreads;
    const auto combine_x = 1U + (args.hidden - 1U) / combine_threads;
    if (scratch.routes.size_bytes() < expert_batch_decode::compact_tile_bytes(rows, TopK, Experts, height) ||
        std::uint64_t{rows} * TopK > scratch.projections.size_bytes() / sizeof(std::uint16_t) / args.hidden ||
        !grid_launchable(gate_x, tiles, threads, kBackendGridLimits) ||
        !grid_launchable(down_x, tiles, threads, kBackendGridLimits) ||
        !grid_launchable(combine_x, rows, combine_threads, kBackendGridLimits))
        return std::nullopt;

    auto plan = expert_batch_decode::compact_tile_output(scratch.routes.data(), rows, TopK, Experts, height);
    plan.local_slots = false;  // Projections address the original assignment images.
    auto* projections = reinterpret_cast<std::uint16_t*>(scratch.projections.data());
    const expert_batch_decode::CompactRoutes routes{args.ids, args.failure, rows * TopK, TopK, 0U, Experts};
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if constexpr (SmallUnion) {
        namespace step = cuda_core::resident_tail;
        const unsigned gate_bytes = cuda_union_stage_bytes<Format>(args.hidden, 2U * geometry.gate_columns, waves);
        const unsigned down_bytes = cuda_union_stage_bytes<Format>(args.intermediate, geometry.down_columns, waves);
        if (rows > verify_union::max_rows || gate_bytes == 0U || down_bytes == 0U) return std::nullopt;
        constexpr unsigned planner_threads = ((Experts + 31U) / 32U) * 32U;
        const auto build = step::launch_variants(
            detail::compact_small_decode<Experts, planner_threads, EntryComplete>,
            detail::compact_small_decode<Experts, planner_threads, EntryPdl>,
            1U, planner_threads, 0U, stream, routes, plan);
        if (build != cudaSuccess) return build;
        const auto project = [&]<bool Gate>(unsigned columns, unsigned bytes) {
            return step::launch_variants(
                detail::project_decode_tiles<Format, TopK, Gate, 0U, true, EntryComplete>,
                detail::project_decode_tiles<Format, TopK, Gate, 0U, true, EntryPdl>,
                dim3(columns, tiles), threads, bytes, stream, args, plan, projections);
        };
        if (const auto status = project.template operator()<true>(gate_x, gate_bytes); status != cudaSuccess)
            return status;
        if (const auto status = project.template operator()<false>(down_x, down_bytes); status != cudaSuccess)
            return status;
        return step::launch_variants(detail::combine_decode_tiles<TopK, EntryComplete>,
                                     detail::combine_decode_tiles<TopK, EntryPdl>,
                                     dim3(combine_x, rows), combine_threads, 0U, stream, args, projections);
    }
#endif
    if (const auto status = expert_batch_decode::enqueue_compact<Experts>(
            routes, plan, stream);
        status != kVerifyUnionSuccess) return status;

#if defined(__HIPCC__)
    const unsigned stage = std::max(union_stage_bytes<Format, 2U>(args.hidden),
                                    union_stage_bytes<Format, 4U>(args.hidden));
#else
    constexpr unsigned stage = 0U;
#endif
    const auto project = [&]<unsigned FixedRows>(unsigned lds) {
        detail::project_decode_tiles<Format, TopK, true, FixedRows><<<dim3(gate_x, tiles), threads, lds, stream>>>(
            args, plan, projections);
        if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
        detail::project_decode_tiles<Format, TopK, false, FixedRows><<<dim3(down_x, tiles), threads, 0U, stream>>>(
            args, plan, projections);
        return verify_union_last_error();
    };
    auto project_status = kVerifyUnionSuccess;
#if defined(__HIPCC__)
    if constexpr (Format == packed::MatrixFormat::nvfp4) {
        static const bool width_tile = envcfg::flag("STRIX_HIP_MOE_NVFP4_WIDTH_TILE", true, EnvFlagMatch::exact);
        if (width_tile) {
            project_status = expert_batch_decode::hip_nvfp4_register_rows(rows, TopK, Experts) == 2U
                ? project.template operator()<2U>(0U)
                : project.template operator()<4U>(0U);
        } else {
            project_status = project.template operator()<0U>(stage);
        }
    } else
#endif
    {
        project_status = project.template operator()<0U>(stage);
    }
    if (project_status != kVerifyUnionSuccess) return project_status;
    detail::combine_decode_tiles<TopK><<<dim3(combine_x, rows), combine_threads, 0U, stream>>>(args, projections);
    return verify_union_last_error();
}
}  // namespace strix::moe_core::microscaled_r1

namespace strix::moe_core::expert_batch_decode {

#if defined(__HIPCC__)
inline bool whole_decode_tiles_selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_GROUPED_WHOLE_EXPERT", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool short_hip_batch_selected() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_BATCH_ROWS", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool staged_decode_selected() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_STAGED_DECODE", true, EnvFlagMatch::exact);
    return enabled;
}
#elif defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
inline bool cuda_nvfp4_tiles_selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_CUDA_NVFP4_TILES", true, EnvFlagMatch::exact);
    return enabled;
}
#endif

template<unsigned Experts, unsigned TopK>
[[nodiscard]] inline std::optional<microscaled_r1::VerifyUnionError> try_launch(
    weight::microscaled::MatrixFormat format, unsigned rows, const microscaled_r1::Args& args,
    const microscaled_r1::ExpertBatchDecodeWorkspace& scratch, microscaled_r1::VerifyUnionStream stream,
    bool verify_window = false, [[maybe_unused]] bool cuda_small_union = false) {
#if defined(__HIPCC__)
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    const auto verify_mode = verify_window ? grouped_verify_mode() : PackedRowsMode::automatic;
    const bool narrow_verify = verify_window && narrow_verify_enabled(verify_mode, hip);
    const auto packed_mode = packed_rows_mode();
    const bool incumbent = admit_packed_rows(rows, packed_mode, narrow_verify);
#if defined(__HIPCC__)
    const bool whole_expert_verify = admit_hip_whole_expert_verify(
        rows, packed_mode, verify_window, verify_mode, short_hip_batch_selected());
#else
    constexpr bool whole_expert_verify = false;
#endif
    if (!incumbent && !whole_expert_verify) return std::nullopt;
    using enum weight::microscaled::MatrixFormat;
    const auto launch = [&]<weight::microscaled::MatrixFormat Format>()
        -> std::optional<microscaled_r1::VerifyUnionError> {
        if (!microscaled_r1::fits_expert_batch_decode<Format, TopK>(args, rows, scratch.activations))
            return std::nullopt;
#if defined(__HIPCC__)
        // A narrow verify window can retain each expert's weight fragment while
        // all of its routed rows consume it, with no global projection scratch.
        if (whole_expert_verify) {
            if (const auto status = microscaled_r1::try_launch_hip_whole_expert<Format, TopK>(args, rows, stream, true))
                return status;
        }
        if (!incumbent) return std::nullopt;
        if (whole_decode_tiles_selected() && staged_decode_selected()) {
            if (const auto status = microscaled_r1::try_launch_whole_decode_tiles<Format, Experts, TopK>(
                    args, rows, scratch, stream))
                return status;
        }
        if (staged_decode_selected()) {
            if (const auto status = microscaled_r1::try_launch_staged_expert_batch_decode<Format, Experts, TopK>(
                    args, rows, scratch, stream))
                return status;
        }
#elif defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
        if (admit_cuda_small_union(cuda_small_union, verify_window, rows, packed_mode, verify_mode)) {
            if (const auto status = microscaled_r1::try_launch_staged_expert_batch_decode<Format, Experts, TopK, true>(
                    args, rows, scratch, stream)) return status;
        }
        if constexpr (Format == nvfp4) {
            if (rows >= 8U && cuda_nvfp4_tiles_selected()) {
                if (const auto status = microscaled_r1::try_launch_staged_expert_batch_decode<Format, Experts, TopK>(
                        args, rows, scratch, stream))
                    return status;
            }
        }
#endif
        return microscaled_r1::launch_expert_batch_decode<Format, TopK>(args, rows, scratch.activations, stream);
    };
    if (format == nvfp4) return launch.template operator()<nvfp4>();
    if (format == mxfp8) return launch.template operator()<mxfp8>();
    return std::nullopt;
}

}  // namespace strix::moe_core::expert_batch_decode
#endif
