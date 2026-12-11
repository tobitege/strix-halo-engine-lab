#pragma once
// sm_120 body of the grouped MXFP8 expert projection (moeport phase 2 part F, MXFP8 coda layers; docs:
// wave4/merge/moeport-SPEC.md). Stage layout, policy and coordinate maps: grouped_mxfp8_layout.hpp.
// Plan-driven grid with BM 16 / 64 / 128 tiles (see src/core/NOTICE.md for attribution):
// BK 128, three stages and PDL launch. The projection uses mma.sync m16n8k32
// kind::mxf8f6f4.block_scale (E4M3 x E4M3, UE8M0 per 32 inputs, scale_vec::1X) on a cp.async ring, fused epilogue
// (expert scale x row scale, FP32 or BF16 store), PDL through resident_tail.
//
// Numerics (identity of the body): out[s][o] = fl(acc * fl(expert_scale * row_scale)), acc = FP32 chain over the 32-input
// blocks in ascending k, one block-scaled MMA per block. Each output depends only on its own (row, output) operands.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "moe_core/expert_activation.hpp"
#include "expert_fused.cuh"

#include "grouped_mxfp8_layout.hpp"
#include "../../ptx.cuh"
#include "../../resident_tail.cuh"

namespace strix::cuda::core::grouped_mxfp8::sm120 {

// One expert: weight codes N x K E4M3 row-major, scales N x K / 32 UE8M0 row-major, FP32 expert scale.
struct Expert {
    const std::uint8_t* codes{};
    const std::uint8_t* scales{};
    float scale{1.0F};
};

// Plan-driven projection. Sorted row s (expert-sorted assignment, plan tile s / tile_rows) reads activation image row
// row_index[s] (identity when null; padding entries are never read) and writes output + s output_row (FP32 or BF16 elements).
struct Args {
    const std::uint32_t* plan{};      // expert_tile_assignment plan words (grouped_w4a4_layout.hpp plan_*_word), max_ctas tiles
    const Expert* experts{};
    const std::uint8_t* act_codes{};  // image row i: codes at i K
    const std::uint8_t* act_scales{}; // image row i: scales at i K / 32
    const std::uint32_t* row_index{};
    const float* row_scale{};         // per image row; null: 1
    void* output{};
    std::size_t output_row{};
    unsigned inputs{}, outputs{};
    unsigned max_ctas{}, tile_rows{};  // set by launch_small_m
};

struct GateQuantize {
    std::uint8_t* codes;
    std::uint8_t* scales;
    const unsigned* failure;
    float gate_cap, up_cap;
};
using FusedGateArgs = expert_fused::ProjectionArgs<Args, GateQuantize>;
using FusedDownArgs = expert_fused::ProjectionArgs<Args, expert_fused::DownTail>;

// Activation quantiser input: row r of the image is source row index[r] (identity when null), `width` values.
template <class T>
struct QuantizeArgs {
    const T* source{};
    std::size_t source_row{};
    const std::uint32_t* index{};
    unsigned rows{}, width{};
    std::uint8_t* codes{};   // row r at codes + r width
    std::uint8_t* scales{};  // row r at scales + r width / 32
};

namespace detail {

__device__ __forceinline__ float load_value(const float* p) { return *p; }
__device__ __forceinline__ float load_value(const std::uint16_t* p) {  // BF16 bits
    return __uint_as_float(static_cast<unsigned>(*p) << 16U);
}

__device__ __forceinline__ std::uint8_t e4m3_rn_satfinite(float v) {
    std::uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(0.0F), "f"(v));
    return static_cast<std::uint8_t>(bits & 0xFFU);
}

__device__ __forceinline__ std::uint16_t bf16_rn(float v) {
    std::uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(v));
    return bits;
}

__device__ __forceinline__ unsigned lds32(const std::uint8_t* p) { return *reinterpret_cast<const unsigned*>(p); }

// D = A (16 x 32 E4M3, scale per row) x B (32 x 8 E4M3, scale per column) + C; scale byte 0 of sa / sb, thread selector 0.
__device__ __forceinline__ void mma_m16n8k32(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sa,
                                             unsigned sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                 ".f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sa; (void)sb;
    __trap();
#endif
}

}  // namespace detail

// One warp per 32-input block, lane = input. Grid (cdiv(width / 32, 8), rows), 256 threads.
// The body is one warp of grid block (bx, row); the small-M prologue (grouped_w4a4.cu small_m_prologue) runs it from a
// flattened block range of its own grid.
template <class T>
__device__ __forceinline__ void quantize_rows_block(const QuantizeArgs<T>& a, unsigned bx, unsigned row) {
    const unsigned lane = threadIdx.x & 31U, block = bx * 8U + (threadIdx.x >> 5U);
    if (block >= a.width / kBlock || row >= a.rows) return;
    const std::size_t source_row = a.index ? a.index[row] : row;
    const float x = detail::load_value(a.source + source_row * a.source_row + block * kBlock + lane);
    float amax = fabsf(x);
#pragma unroll
    for (unsigned d = 16U; d != 0U; d >>= 1U) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, static_cast<int>(d)));
    if (__any_sync(0xffffffffU, x != x)) amax = __int_as_float(0x7fc00000);  // fmaxf drops NaN: a NaN block -> exponent 255
    const std::uint8_t e = act_block_exponent(amax);
    a.codes[std::size_t{row} * a.width + block * kBlock + lane] = detail::e4m3_rn_satfinite(__fmul_rn(x, act_block_inverse(e)));
    if (lane == 0U) a.scales[std::size_t{row} * (a.width / kBlock) + block] = e;
}

template <class T>
__global__ void __launch_bounds__(256) quantize_rows(const QuantizeArgs<T> a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    quantize_rows_block<T>(a, blockIdx.x, blockIdx.y);
}

// Each group of eight lanes with the same lane % 4 owns 32 channels of
// one row (grouped_mxfp8_layout.hpp gate_quantize_*). Reduce within that group using the standalone MXFP8 quantizer's
// exponent and NaN rules, and write codes and the scale directly from registers. Used by the split small-M gate-up
// (small_m_gate, a 64-output tile) and the fused body alike: the codes and scales equal activation + quantize_rows.
template <class P, unsigned Fragments>
__device__ __forceinline__ void store_quantized_gate(const FusedGateArgs& a,
                                                    const float (&acc)[4][Fragments][4],
                                                    unsigned first, unsigned rows, unsigned live,
                                                    unsigned first_output, unsigned warp, unsigned lane, float outer) {
    namespace act = ::strix::moe_core::expert_activation::detail;
    const ::strix::moe::SoftcappedSwiglu<act::DeviceMath> activation{a.tail.gate_cap, a.tail.up_cap};
    const unsigned width = a.outputs / 2U;
    const unsigned first_col = first_output / 2U;
#pragma unroll
    for (unsigned nt = 0U; nt < Fragments; ++nt) {
        if (nt >= live) continue;
#pragma unroll
        for (unsigned z = 0U; z < 2U; ++z) {
            float values[2][2];
            float amax = 0.0F;
            unsigned nan = 0U;
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt) {
#pragma unroll
                for (unsigned half = 0U; half < 2U; ++half) {
                    const unsigned j = gate_quantize_accumulator(z, half);
                    const auto bits = act::activate_bf16(activation, __fmul_rn(acc[mt][nt][j], outer),
                                                        __fmul_rn(acc[mt + 2U][nt][j], outer));
                    const float value = __uint_as_float(static_cast<unsigned>(bits) << 16U);
                    values[mt][half] = value;
                    amax = fmaxf(amax, fabsf(value));
                    nan |= value != value;
                }
            }
#pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, delta));
                nan |= __shfl_xor_sync(0xffffffffU, nan, delta);
            }
            const unsigned row = acc_row<P>(warp, nt, lane, z);
            if (row >= rows) continue;
            const auto scale = act_block_exponent(nan ? __int_as_float(0x7fc00000) : amax);
            const float inverse = act_block_inverse(scale);
            const std::size_t assignment = first + row;
            auto* dst = a.tail.codes + assignment * width + first_col;
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt) {
#pragma unroll
                for (unsigned half = 0U; half < 2U; ++half)
                    dst[gate_quantize_channel(mt, half, lane)] =
                        detail::e4m3_rn_satfinite(__fmul_rn(values[mt][half], inverse));
            }
            if (gate_quantize_scale_lane(lane)) a.tail.scales[assignment * (width / kBlock) + first_col / kBlock] = scale;
        }
    }
}

// Grid (outputs / BN, cdiv(tile_rows, BM), max_ctas). CTA (x, y, z): outputs [BN x, BN x + BN) of plan tile z, sorted rows
// [z tile_rows + BM y, ... + BM) clipped to the tile's row_end. Tiles at or past the live word exit.
template <class P, bool Bf16Out = false, class ProjArgs = Args>
__global__ void __launch_bounds__(Policy<P>::kThreads, 1) projection(const ProjArgs a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    using Q = Policy<P>;
    using L = typename Q::Layout;
    constexpr unsigned T = Q::kThreads, kM = L::column_fragments, kN = L::row_fragments;
    constexpr unsigned kCodeChunks = (8U * Q::kStageRows + T - 1U) / T, kScaleChunks = (Q::kStageRows + T - 1U) / T;
    namespace ptx = ::strix::cuda::core::ptx;

    constexpr bool gate = std::is_same_v<ProjArgs, FusedGateArgs>;
    if constexpr (gate) {
        static_assert(Q::kBN == kGateQuantizeOutputs);
        if (a.tail.failure && *a.tail.failure != 0U) return;
    } else if constexpr (std::is_same_v<ProjArgs, FusedDownArgs>) {
        if (a.tail.combine.failure && *a.tail.combine.failure != 0U) return;
    }
    const unsigned tile = blockIdx.z;
    const unsigned live_tiles = a.plan[plan_live_word(a.max_ctas)];
    if (tile >= live_tiles || tile >= a.max_ctas) return;
    const unsigned expert = a.plan[plan_expert_word(tile)];
    const unsigned row_end = a.plan[plan_row_end_word(a.max_ctas, tile)];
    const unsigned tile_end = row_end < (tile + 1U) * a.tile_rows ? row_end : (tile + 1U) * a.tile_rows;
    const unsigned first = tile * a.tile_rows + blockIdx.y * Q::kBM;
    if (blockIdx.y * Q::kBM >= a.tile_rows || first >= tile_end) return;
    const unsigned rows = tile_end - first < Q::kBM ? tile_end - first : Q::kBM, rows8 = (rows + 7U) & ~7U;
    const Expert ex = a.experts[expert];
    const unsigned K = a.inputs, first_output = blockIdx.x * Q::kBN;
    const std::size_t scale_row = K / kBlock;
    const auto weight_row = [&](unsigned r) {
        const unsigned logical = first_output + r;
        if constexpr (gate) return moe_core::expert_small_m::paired_gate_channel(logical, a.outputs / 2U);
        else return logical;
    };
    const auto image_row = [&](unsigned r) -> std::size_t { return a.row_index ? a.row_index[first + r] : first + r; };

    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;

    // Per-thread copy sources, resolved once; stage s adds 128 s code bytes and 4 s scale bytes.
    const std::uint8_t* code_src[kCodeChunks];
    std::uint32_t code_dst[kCodeChunks];
    bool code_issue[kCodeChunks], code_ok[kCodeChunks];
#pragma unroll
    for (unsigned j = 0; j < kCodeChunks; ++j) {
        const unsigned c = thread + T * j, r = c / 8U, part = c % 8U;
        code_issue[j] = c < 8U * Q::kStageRows;
        code_ok[j] = code_issue[j];
        code_src[j] = ex.codes;
        code_dst[j] = base + stage_offset(r, 16U * part);
        if (!code_issue[j]) continue;
        if (r < Q::kBN) {
            code_src[j] = ex.codes + std::size_t{weight_row(r)} * K + 16U * part;
        } else {
            const unsigned ar = r - Q::kBN;
            code_ok[j] = ar < rows;
            code_issue[j] = ar < rows8;
            code_src[j] = a.act_codes + image_row(code_ok[j] ? ar : 0U) * K + 16U * part;
        }
    }
    const std::uint8_t* scale_src[kScaleChunks];
    std::uint32_t scale_dst[kScaleChunks];
    bool scale_issue[kScaleChunks], scale_ok[kScaleChunks];
#pragma unroll
    for (unsigned j = 0; j < kScaleChunks; ++j) {
        const unsigned r = thread + T * j;
        scale_issue[j] = r < Q::kStageRows;
        scale_ok[j] = scale_issue[j];
        scale_src[j] = ex.scales;
        scale_dst[j] = base + stage_offset(r, kScaleOffset);
        if (!scale_issue[j]) continue;
        if (r < Q::kBN) {
            scale_src[j] = ex.scales + std::size_t{weight_row(r)} * scale_row;
        } else {
            const unsigned ar = r - Q::kBN;
            scale_ok[j] = ar < rows;
            scale_issue[j] = ar < rows8;
            scale_src[j] = a.act_scales + image_row(scale_ok[j] ? ar : 0U) * scale_row;
        }
    }
    const auto load = [&](unsigned stage, unsigned slot) {
        const unsigned offset = slot * Q::kStageBytes;
#pragma unroll
        for (unsigned j = 0; j < kCodeChunks; ++j)
            if (code_issue[j]) ptx::cp_async16_zfill(code_dst[j] + offset, code_src[j] + std::size_t{kStageInputs} * stage, code_ok[j]);
#pragma unroll
        for (unsigned j = 0; j < kScaleChunks; ++j)
            if (scale_issue[j])
                ptx::cp_async4_zfill(scale_dst[j] + offset, scale_src[j] + std::size_t{kBlocksPerStage} * stage, scale_ok[j]);
    };

    // Fragment offsets inside a stage (block kb adds 32 B; A row + 8 adds 8 rows; high half adds 16 B).
    const unsigned live = live_blocks<P>(warp, rows);
    unsigned a_off[kM], sa_off[kM], b_off[kN], sb_off[kN];
#pragma unroll
    for (unsigned mt = 0; mt < kM; ++mt) {
        a_off[mt] = stage_offset(a_row<P>(warp, mt, lane, 0U), a_byte(0U, lane, 0U));
        sa_off[mt] = stage_offset(a_scale_row<P>(warp, mt, lane), kScaleOffset);
    }
#pragma unroll
    for (unsigned nt = 0; nt < kN; ++nt) {
        b_off[nt] = stage_offset(b_row<P>(warp, nt, lane), b_byte(0U, lane, 0U));
        sb_off[nt] = stage_offset(b_row<P>(warp, nt, lane), kScaleOffset);
    }

    const unsigned stages = K / kStageInputs;
    float acc[kM][kN][4]{};
#pragma unroll
    for (unsigned s = 0; s < Q::kStages - 1U; ++s) {
        if (s < stages) load(s, s);
        ptx::cp_async_commit();
    }
    for (unsigned s = 0; s < stages; ++s) {
        ptx::cp_async_wait<static_cast<int>(Q::kStages - 2U)>();
        __syncthreads();  // stage s visible; every warp is past stage s - 1, whose slot the next load reuses
        if (s + Q::kStages - 1U < stages) load(s + Q::kStages - 1U, (s + Q::kStages - 1U) % Q::kStages);
        ptx::cp_async_commit();
        if (live == 0U) continue;  // warp-uniform
        const std::uint8_t* stage = smem + (s % Q::kStages) * Q::kStageBytes;
        unsigned sa_word[kM], sb_word[kN];
#pragma unroll
        for (unsigned mt = 0; mt < kM; ++mt) sa_word[mt] = detail::lds32(stage + sa_off[mt]);
#pragma unroll
        for (unsigned nt = 0; nt < kN; ++nt)
            if (nt < live) sb_word[nt] = detail::lds32(stage + sb_off[nt]);
#pragma unroll
        for (unsigned kb = 0; kb < kBlocksPerStage; ++kb) {
            unsigned af[kM][4];
#pragma unroll
            for (unsigned mt = 0; mt < kM; ++mt) {
                const std::uint8_t* p = stage + a_off[mt] + 32U * kb;
                af[mt][0] = detail::lds32(p);
                af[mt][1] = detail::lds32(p + 8U * kRowBytes);
                af[mt][2] = detail::lds32(p + 16U);
                af[mt][3] = detail::lds32(p + 8U * kRowBytes + 16U);
            }
#pragma unroll
            for (unsigned nt = 0; nt < kN; ++nt) {
                if (nt >= live) continue;
                const std::uint8_t* p = stage + b_off[nt] + 32U * kb;
                const unsigned b0 = detail::lds32(p), b1 = detail::lds32(p + 16U), sb = sb_word[nt] >> (8U * kb);
#pragma unroll
                for (unsigned mt = 0; mt < kM; ++mt) detail::mma_m16n8k32(acc[mt][nt], af[mt], b0, b1, sa_word[mt] >> (8U * kb), sb);
            }
        }
    }
    ptx::cp_async_wait<0>();

    if constexpr (gate) {
        store_quantized_gate<P>(a, acc, first, rows, live, first_output, warp, lane, ex.scale);
    } else {
        // Fused epilogue: expert scale x row scale, one FP32 product per (row, output).
#pragma unroll
        for (unsigned nt = 0; nt < kN; ++nt) {
            if (nt >= live) continue;
#pragma unroll
            for (unsigned z = 0; z < 4U; ++z) {
                const unsigned row = acc_row<P>(warp, nt, lane, z);
                if (row >= rows) continue;
                const float rs = a.row_scale ? a.row_scale[image_row(row)] : 1.0F;
                const float m = __fmul_rn(ex.scale, rs);
                const std::size_t at0 = std::size_t{first + row} * a.output_row + first_output;
#pragma unroll
                for (unsigned mt = 0; mt < kM; ++mt) {
                    const std::size_t at = at0 + acc_output<P>(warp, mt, lane, z);
                    const float v = __fmul_rn(acc[mt][nt][z], m);
                    if constexpr (Bf16Out) static_cast<std::uint16_t*>(a.output)[at] = detail::bf16_rn(v);
                    else static_cast<float*>(a.output)[at] = v;
                }
            }
        }
        if constexpr (std::is_same_v<ProjArgs, FusedDownArgs>)
            expert_fused::combine_down<Q::kBN, Q::kBM>(a.tail, first, rows, first_output);
    }
}

// Activation quantiser launch (PDL through resident_tail).
template <class T>
cudaError_t quantize(const QuantizeArgs<T>& args, cudaStream_t stream) {
    if (args.width % kBlock != 0U || args.rows == 0U || args.rows > 65535U) return cudaErrorInvalidValue;
    const dim3 grid(cdiv(args.width / kBlock, 8U), args.rows);
    return ::strix::cuda_core::resident_tail::launch_step(&quantize_rows<T>, grid, dim3(256U), 0U, stream, args);
}

// Small-M launch, parallel to grouped_w4a4::sm120::launch_small_m: Policy = a grouped_w4a4 TilePolicy (SmallM16N32 ...),
// grid (cdiv(N, BN), cdiv(tile_rows, BM), max_ctas) read straight from the plan (no descriptor pass).
template <class P, bool Bf16Out = false, class ProjArgs = Args>
cudaError_t launch_small_m(const ProjArgs& args, unsigned max_ctas, unsigned tile_rows, cudaStream_t stream) {
    using Q = Policy<P>;
    if (args.outputs % Q::kBN != 0U || args.inputs % Q::kBK != 0U || args.inputs == 0U || max_ctas == 0U ||
        max_ctas > 65535U || tile_rows == 0U || args.plan == nullptr || args.experts == nullptr)
        return cudaErrorInvalidValue;
    const auto kernel = &projection<P, Bf16Out, ProjArgs>;
    if constexpr (Q::kSmemBytes > kDefaultSharedBytes) {
        const auto attr =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Q::kSmemBytes));
        if (attr != cudaSuccess) return attr;
    }
    auto a = args;
    a.max_ctas = max_ctas;
    a.tile_rows = tile_rows;
    const dim3 grid(args.outputs / Q::kBN, cdiv(tile_rows, Q::kBM), max_ctas);
    return ::strix::cuda_core::resident_tail::launch_step(kernel, grid, dim3(Q::kThreads), Q::kSmemBytes, stream, a);
}

}  // namespace strix::cuda::core::grouped_mxfp8::sm120
