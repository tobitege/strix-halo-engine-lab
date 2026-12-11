#pragma once

#include "gemm_q.cuh"
#include "../block_fma.cuh"
#include "../dense/row_weight_tile.cuh"
#include "strix/attn/cache_rows.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/tensor_projection.hpp"

#include <cuda_fp8.h>
#include <string>

namespace strix::cuda::core::lowprec {

struct LocalRowWeightMember {
    lp::GemmQArgs args;
    unsigned first_tile;
    unsigned splits;
};

struct LocalRowWeightBatch {
    LocalRowWeightMember members[lp::kTensorAttentionGroupMax];
    unsigned count;
};

namespace detail {

__device__ __forceinline__ std::uint32_t pack_bf16_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    std::uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    return std::uint32_t{formats::scalar_float::bf16_encode(lo)} |
           (std::uint32_t{formats::scalar_float::bf16_encode(hi)} << 16U);
#endif
}

template <lp::Format W>
__device__ std::uint32_t pair_bytes(lp::OperandView view, std::size_t row, std::size_t rows,
                                    std::size_t k, std::size_t end) {
    if (row >= rows || k >= end) return 0U;
    const auto* ptr = static_cast<const std::uint8_t*>(view.data) + row * view.row_stride_bytes;
    if (view.column_stride_bytes == 1U && end - k >= 2U) {
        const auto* pair = ptr + k;
        if (reinterpret_cast<std::uintptr_t>(pair) % alignof(std::uint16_t) == 0U)
            return __ldg(reinterpret_cast<const std::uint16_t*>(pair));
        return load_word<2>(pair);
    }
    const lp::operand::Bound bound{lp::Operand{W}, view};
    const auto lo = lp::operand::raw_code(bound, row, k);
    const auto hi = end - k >= 2U ? lp::operand::raw_code(bound, row, k + 1U) : 0U;
    return lo | (hi << 8U);
}

// Every W6 K16 fragment uses one group scale and the same chunked
// low/high planes consumed by HIP. A row with an even number of groups
// keeps both code planes dword aligned.
struct Group6Pair {
    const std::uint8_t* row;
    q6p::BlockOffsets offset;
    float scale;
    bool aligned;

    __device__ std::uint32_t word(const std::uint8_t* bytes) const {
        return aligned ? __ldg(reinterpret_cast<const std::uint32_t*>(bytes)) : load_word<4>(bytes);
    }

    __device__ std::uint32_t bf16(unsigned pair) const {
        const auto half = pair / 16U;
        const auto in = pair % 16U;
        const auto low = word(row + offset.qs + half * 8U + (in / 8U) * 4U);
        const auto high = word(row + offset.qh + half * 4U);
        const auto lo = scale * static_cast<float>(q6p::tile_code(low, high, in));
        const auto hi = scale * static_cast<float>(q6p::tile_code(low, high, in + 1U));
        return pack_bf16_pair(lo, hi);
    }
};

// W6 group-scale policy. pre (EXACT contract, default): B = bf16(scale * code) per weight. post (FAST/TURBO switch):
// B = exact codes, FP32 group partial, acc += scale * partial once per group (mma_tile.cuh block_fma design).
enum class W6Scale : unsigned char { pre, post };

// Post-scale magic-number unpack (mma_tile.cuh u4 style): u holds two 6-bit values in its bytes 0 and 1; BF16 0x43uu is
// 128 + u, and one BF16x2 subtract of 160 gives the signed codes u - 32 (exact).
__device__ __forceinline__ std::uint32_t w6_codes_bf16x2(std::uint32_t u) {
    const auto biased = __byte_perm(u, 0x43U, 0x4140U);
    const auto value = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&biased), __float2bfloat162_rn(160.0F));
    return *reinterpret_cast<const std::uint32_t*>(&value);
}

// Eight consecutive activations k .. k + 7 of one row as four BF16 pairs (zero past the last row). Vector path: one
// 16-byte load (BF16) or two (FP32, rounded with the same encode as the pre path).
template <lp::Format A>
__device__ __forceinline__ void w6_activation8(lp::GemmQArgs args, std::size_t row, std::size_t k, std::size_t end,
                                               bool vector, std::uint32_t (&x)[4]) {
    x[0] = x[1] = x[2] = x[3] = 0U;
    if (row >= args.m) return;
    const auto* activation = static_cast<const std::uint8_t*>(args.a.data) + row * args.a.row_stride_bytes;
    if constexpr (A == lp::Format::fp32) {
        using ::strix::attn::cache_rows::encode;
        float v[8];
        if (vector) {
            const auto lo = __ldg(reinterpret_cast<const float4*>(activation) + k / 4U);
            const auto hi = __ldg(reinterpret_cast<const float4*>(activation) + k / 4U + 1U);
            v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
        } else {
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e)
                v[e] = *reinterpret_cast<const float*>(activation + (k + e) * args.a.column_stride_bytes);
        }
#pragma unroll
        for (unsigned w = 0U; w < 4U; ++w)
            x[w] = std::uint32_t{encode(v[2U * w])} | (std::uint32_t{encode(v[2U * w + 1U])} << 16U);
    } else if (vector) {
        const auto q = __ldg(reinterpret_cast<const uint4*>(activation + 2U * k));
        x[0] = q.x; x[1] = q.y; x[2] = q.z; x[3] = q.w;
    } else {
#pragma unroll
        for (unsigned w = 0U; w < 4U; ++w) x[w] = read_native<A>(args.a, row, args.m, k + 2U * w, end);
    }
}

// W6 post-scale K loop (FAST/TURBO): one 32-K group per iteration in the mma_tile.cuh perm8 K order. Lane t owns K
// 8t .. 8t + 7 of the group: its eight codes are q6p32 qs word t (byte i = lo4(c[8t+i]) | lo4(c[8t+4+i]) << 4) plus
// qh word t / 2, and its activations are eight consecutive values per row. MMA step j takes K 8t + 4j + {0,1} in slots
// 2t, 2t+1 and 8t + 4j + {2,3} in slots 8 + 2t, 9 + 2t for A and B alike. The FP32 group partial gets the scale once
// (block_fma). q6p ranges start and end on group boundaries (prepare_q6p_row_weight).
template <lp::Format A, unsigned TilesM>
__device__ __forceinline__ void w6_post_scale_dot(WarpTile tile, lp::GemmQArgs args, lp::RowWeightRange range,
                                                  float (&acc)[TilesM][4]) {
    constexpr std::size_t element = A == lp::Format::fp32 ? 4U : 2U;
    const bool vector = args.a.column_stride_bytes == element && args.a.row_stride_bytes % 16U == 0U &&
                        reinterpret_cast<std::uintptr_t>(args.a.data) % 16U == 0U;
    const unsigned t = tile.lane_in_group;
    const auto col = tile.n + tile.group;
    const bool live_col = col < args.n;
    const auto* weights = static_cast<const std::uint8_t*>(args.b.data) + col * args.b.row_stride_bytes;
    const bool aligned = args.b.row_stride_bytes % 4U == 0U || col % 2U == 0U;
    const unsigned live = args.m - tile.m > kTileM ? TilesM : 1U;
    const unsigned f0 = 2U * (t % 2U);
    for (auto k0 = range.first; k0 < range.end; k0 += 32U) {
        std::uint32_t b[2][2]{};
        float scale = 0.0F;
        if (live_col) {
            const auto offset = q6p::block_offsets(args.k, k0 / 32U);
            const Group6Pair group{weights, offset, 0.0F, aligned};
            scale = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const std::uint16_t*>(weights + offset.d))));
            const auto qs = group.word(weights + offset.qs + 4U * t);
            const auto qh = group.word(weights + offset.qh + 4U * (t / 2U));
#pragma unroll
            for (unsigned j = 0U; j < 2U; ++j) {
                const unsigned f = f0 + j;
                b[j][0] = w6_codes_bf16x2(((qs >> (4U * j)) & 0x0F0FU) | (((qh >> (2U * f)) & 0x0303U) << 4U));
                b[j][1] = w6_codes_bf16x2(((qs >> (16U + 4U * j)) & 0x0F0FU) | (((qh >> (16U + 2U * f)) & 0x0303U) << 4U));
            }
        }
        float part[TilesM][4]{};
#pragma unroll
        for (unsigned m = 0U; m < TilesM; ++m) {
            if (m >= live) break;
            const auto row = tile.m + m * kTileM + tile.group;
            std::uint32_t x[2][4];
            w6_activation8<A>(args, row, k0 + 8U * t, range.end, vector, x[0]);
            w6_activation8<A>(args, row + 8U, k0 + 8U * t, range.end, vector, x[1]);
#pragma unroll
            for (unsigned j = 0U; j < 2U; ++j)
                ptx::mma_bf16(part[m], x[0][2U * j], x[1][2U * j], x[0][2U * j + 1U], x[1][2U * j + 1U], b[j][0], b[j][1]);
        }
        // c columns 2t, 2t+1 are B columns held by lanes 4 * (2t) and 4 * (2t + 1). Warp-uniform loop.
        const float s0 = __shfl_sync(0xffffffffU, scale, 8U * t);
        const float s1 = __shfl_sync(0xffffffffU, scale, 8U * t + 4U);
#pragma unroll
        for (unsigned m = 0U; m < TilesM; ++m) ::strix::cuda::core::mma::block_fma(acc[m], part[m], s0, s1);
    }
}

__device__ inline Group6Pair group6_pair(lp::OperandView view, std::size_t row, std::size_t width, std::size_t k) {
    const auto* data = static_cast<const std::uint8_t*>(view.data) + row * view.row_stride_bytes;
    const auto offset = q6p::block_offsets(width, k / 32U);
    const auto scale = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const std::uint16_t*>(data + offset.d))));
    return {data, offset, scale, (view.row_stride_bytes % 4U == 0U || row % 2U == 0U)};
}

template <lp::Format A, lp::Format W, bool TightMixed = false>
__device__ std::uint32_t mixed_word(std::uint32_t packed) {
    float lo, hi;
    if constexpr (W == lp::Format::int8) {
        lo = static_cast<float>(lp::operand::signed_code(W, packed & 0xffU));
        hi = static_cast<float>(lp::operand::signed_code(W, packed >> 8U));
    } else {
        const __half2 expanded{__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3)};
        if constexpr (A == lp::Format::fp16)
            return std::uint32_t{__half_as_ushort(__low2half(expanded))} |
                   (std::uint32_t{__half_as_ushort(__high2half(expanded))} << 16U);
        lo = __low2float(expanded);
        hi = __high2float(expanded);
    }
    if constexpr (TightMixed)
        return pack_bf16_pair(lo, hi);
    else if constexpr (A == lp::Format::bf16)
        return std::uint32_t{formats::scalar_float::bf16_encode(lo)} |
               (std::uint32_t{formats::scalar_float::bf16_encode(hi)} << 16U);
    else
        return std::uint32_t{__half_as_ushort(__float2half_rn(lo))} |
               (std::uint32_t{__half_as_ushort(__float2half_rn(hi))} << 16U);
}

template <bool AlignedFp32 = false, bool Group6 = false, bool Fp8Activation = false>
__device__ inline void store_mixed(lp::GemmQArgs args, lp::GemmQContract contract, lp::RowWeightEpilogue epilogue,
                                    float softcap, std::size_t row, std::size_t col, float dot) {
    const float scale = [&] {
        if constexpr (Group6) {
            return 1.0F;
        } else if constexpr (Fp8Activation) {
            return __fmul_rn(static_cast<const float*>(args.a.scales)[row],
                             static_cast<const float*>(args.b.scales)[col]);
        } else if constexpr (AlignedFp32) {
            const auto* scales = static_cast<const std::uint8_t*>(args.b.scales);
            return *reinterpret_cast<const float*>(scales + col * args.b.scale_row_stride_bytes);
        } else {
            return lp::operand::scale({contract.b, args.b}, col, 0U);
        }
    }();
    const float value = finish_row_weight(__fmul_rn(dot, scale), epilogue, softcap);
    if constexpr (AlignedFp32) {
        auto* output = static_cast<std::uint8_t*>(args.output.data) + row * args.output.row_stride_bytes;
        reinterpret_cast<float*>(output)[col] = value;
    } else {
        store_output(args.output, contract.output, row, col, value);
    }
}

// The fused W8A16 activation word: FP32 row pair -> BF16x2 with the same round-to-nearest-even as the separate
// activation producer for finite input; rows past m read nothing.
__device__ __forceinline__ std::uint32_t fused_a16_word(const lp::GemmQArgs& args, std::size_t row, std::size_t column) {
    if (row >= args.m) return 0U;
    const auto* activation = static_cast<const std::uint8_t*>(args.a.data) + row * args.a.row_stride_bytes;
    const auto values = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(activation) + column);
    return pack_bf16_pair(values.x, values.y);
}

// Fused W8A16 short-row pass (rows <= kTensorW8A16MaxRows: one M tile, grid.y = K partition). The four warps of a CTA
// own four consecutive N tiles = 32 consecutive weight rows, so every K stage is ONE coalesced 32 x 256-byte code tile
// staged by 16-byte cp.async into a kFusedStages ring (rows padded by 16 bytes: the fragment reads hit 16 distinct
// banks). Each warp then runs exactly the MMA sequence of row_weight_dot<..., TightMixed> (same K order, B words built
// from the same bytes by mixed_word, same activation words), so the output bits equal the unstaged body's. The code
// image is immutable while resident: the first stages are issued before the PDL wait, the activation only after it.
inline constexpr unsigned kFusedRows = kWarpsPerBlock * kTileN;
inline constexpr unsigned kFusedStageK = 256U;
inline constexpr unsigned kFusedPitch = kFusedStageK + 16U;
inline constexpr unsigned kFusedStages = 3U;

template <lp::Format A, lp::Format W>
__device__ __forceinline__ void fused_a16_staged_dot(WarpTile tile, lp::GemmQArgs args, lp::RowWeightRange range,
                                                     std::size_t cta_row, bool live, float (&acc)[1][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(A == lp::Format::fp32 && kFusedStages >= 2U && kFusedStageK % 16U == 0U);
    __shared__ __align__(16) std::uint8_t stage[kFusedStages][kFusedRows * kFusedPitch];
    const auto* codes = static_cast<const std::uint8_t*>(args.b.data);
    const auto stages = (range.end - range.first + kFusedStageK - 1U) / kFusedStageK;
    const auto issue = [&](std::size_t s) {
        if (s < stages) {
            const auto k0 = range.first + s * kFusedStageK;
            auto* slot = stage[s % kFusedStages];
            constexpr unsigned chunks_per_row = kFusedStageK / 16U;
            for (unsigned c = threadIdx.x; c < kFusedRows * chunks_per_row; c += kWarpsPerBlock * kWarpSize) {
                const unsigned r = c / chunks_per_row, column = (c % chunks_per_row) * 16U;
                const auto row = cta_row + r;
                // range widths are multiples of 16: a chunk is wholly inside or outside the partition.
                const bool valid = row < args.n && k0 + column < range.end;
                cuda_core::cp_async_16(slot + r * kFusedPitch + column,
                                       valid ? codes + row * args.b.row_stride_bytes + k0 + column : codes, valid);
            }
        }
        cuda_core::cp_async_commit();  // an empty group keeps the pending count uniform
    };
    for (unsigned s = 0U; s + 1U < kFusedStages; ++s) issue(s);
    cuda_core::pdl_wait();
    const auto local = (threadIdx.x / kWarpSize) * kTileN + tile.group;
    const bool row_live = tile.n + tile.group < args.n;
    for (std::size_t s = 0U; s < stages; ++s) {
        cuda_core::cp_async_wait_pending<static_cast<int>(kFusedStages) - 2>();
        __syncthreads();
        issue(s + kFusedStages - 1U);
        if (!live) continue;
        const auto* row_bytes = stage[s % kFusedStages] + local * kFusedPitch;
        const auto k0 = range.first + s * kFusedStageK;
        const auto end = k0 + kFusedStageK < range.end ? k0 + kFusedStageK : range.end;
        for (auto base = k0; base < end; base += 16U) {
            std::uint32_t b[2];
            tile.weights<2U>(b, [&](std::size_t, unsigned j) {
                if (!row_live) return std::uint32_t{0U};
                const auto pair = *reinterpret_cast<const std::uint16_t*>(row_bytes + (base - k0) + j);
                return mixed_word<A, W, true>(pair);
            });
            std::uint32_t a[4];
            tile.activation<2U>(a, [&](std::size_t row, unsigned j) { return fused_a16_word(args, row, base + j); });
            ptx::mma_bf16(acc[0], a[0], a[1], a[2], a[3], b[0], b[1]);
        }
    }
    cuda_core::cp_async_wait_pending<0>();
#else
    (void)tile;
    (void)args;
    (void)range;
    (void)cta_row;
    (void)live;
    (void)acc;
    __trap();
#endif
}

template <lp::Format A, lp::Format W, unsigned TilesM, bool Group6, bool TightMixed = false, bool PostScale = false>
__device__ __forceinline__ void row_weight_dot(WarpTile tile, lp::GemmQArgs args, lp::RowWeightRange range,
                                               float (&acc)[TilesM][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool fp8_activation = A == lp::Format::fp8_e4m3;
    if constexpr (PostScale) {
        static_assert(Group6 && !TightMixed && (A == lp::Format::bf16 || A == lp::Format::fp32));
        w6_post_scale_dot<A, TilesM>(tile, args, range, acc);
    } else if constexpr (fp8_activation) {
        static_assert(!Group6 && W == lp::Format::fp8_e4m3);
        Fp8Tile<A, W, true>::dot_range(tile, args, range.first, range.end, acc);
    } else {
        // Both M tiles consume the same weight fragment. A row retains the same
        // K loop, MMA instruction and epilogue as in a one-tile warp.
        const unsigned live = args.m - tile.m > kTileM ? TilesM : 1U;
        for (auto base = range.first; base < range.end; base += 16U) {
            std::uint32_t b[2];
            if constexpr (Group6) {
                const auto col = tile.n + tile.group;
                b[0] = b[1] = 0U;
                if (col < args.n) {
                    const auto group = group6_pair(args.b, col, args.k, base);
                    const auto pair = static_cast<unsigned>(base % 32U) + 2U * tile.lane_in_group;
                    b[0] = group.bf16(pair);
                    b[1] = group.bf16(pair + 8U);
                }
            } else tile.weights<2U>(b, [&](std::size_t row, unsigned j) {
                if constexpr (TightMixed) {
                    if (row >= args.n) return std::uint32_t{0U};
                    const auto* weight = static_cast<const std::uint8_t*>(args.b.data) + row * args.b.row_stride_bytes;
                    return mixed_word<A, W, true>(streaming_row_pair(weight + base + j));
                } else if constexpr (TilesM == 1U) {
                    return mixed_word<A, W>(pair_bytes<W>(args.b, row, args.n, base + j, range.end));
                } else {
                    if (row >= args.n) return std::uint32_t{0U};
                    const auto* weight = static_cast<const std::uint8_t*>(args.b.data) + row * args.b.row_stride_bytes;
                    const auto pair = __ldg(reinterpret_cast<const std::uint16_t*>(weight + base + j));
                    return mixed_word<A, W>(pair);
                }
            });
#pragma unroll
            for (unsigned m = 0U; m < TilesM; ++m) {
                if (m >= live) break;
                auto next = tile;
                next.m += m * kTileM;
                std::uint32_t a[4];
                next.activation<2U>(a, [&](std::size_t row, unsigned j) {
                    if constexpr (A == lp::Format::fp32 && TightMixed) {
                        return fused_a16_word(args, row, base + j);
                    } else if constexpr (A == lp::Format::fp32) {
                        if (row >= args.m) return std::uint32_t{0U};
                        const auto* activation = static_cast<const std::uint8_t*>(args.a.data) + row * args.a.row_stride_bytes;
                        const auto* pair = reinterpret_cast<const float*>(activation) + base + j;
                        using ::strix::attn::cache_rows::encode;
                        return std::uint32_t{encode(pair[0])} | (std::uint32_t{encode(pair[1])} << 16U);
                    } else if constexpr (TilesM == 1U && !TightMixed) {
                        return read_native<A>(args.a, row, args.m, base + j, range.end);
                    } else {
                        if (row >= args.m) return std::uint32_t{0U};
                        const auto* activation = static_cast<const std::uint8_t*>(args.a.data) + row * args.a.row_stride_bytes;
                        return *reinterpret_cast<const std::uint32_t*>(activation + 2U * (base + j));
                    }
                });
                if constexpr (A == lp::Format::bf16 || A == lp::Format::fp32)
                    ptx::mma_bf16(acc[m], a[0], a[1], a[2], a[3], b[0], b[1]);
                else
                    ptx::mma_f16(acc[m], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
    }
#else
    (void)tile;
    (void)args;
    (void)range;
    (void)acc;
    __trap();
#endif
}

template <lp::Format A, lp::Format W, unsigned TilesM = 1U, bool Group6 = false, bool TightMixed = false,
          bool PostScale = false>
__global__ void row_weight_produce(lp::GemmQArgs args, lp::GemmQContract contract, std::size_t n_tiles,
                                   std::size_t tiles_or_split_width, std::size_t splits, float* partials,
                                   lp::RowWeightEpilogue epilogue, float softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool fused_a16 = TightMixed && A == lp::Format::fp32;
    const auto work = std::size_t{blockIdx.x} * kWarpsPerBlock + threadIdx.x / kWarpSize;
    const auto split = fused_a16 ? blockIdx.y : work / tiles_or_split_width;
    // The fused body stages per CTA (block barriers): its exits are CTA-uniform, and a warp past n_tiles still copies.
    if (split >= splits) return;
    const bool live = !fused_a16 || work < n_tiles;
    const auto index = fused_a16 ? work : work % tiles_or_split_width;
    const auto lane = threadIdx.x % kWarpSize;
    const WarpTile tile{fused_a16 ? 0U : (index / n_tiles) * (TilesM * kTileM),
                        (fused_a16 ? index : index % n_tiles) * kTileN, lane / 4U, lane % 4U};
    const lp::RowWeightPlan plan{args.m, args.n, args.k, splits, 0U};
    const auto range = fused_a16
        ? lp::RowWeightRange{split * tiles_or_split_width, (split + 1U) * tiles_or_split_width}
        : plan.range(split);
    cuda_core::pdl_trigger();
    float acc[TilesM][4]{};
    if constexpr (fused_a16 && TilesM == 1U && !Group6 && !PostScale) {
        fused_a16_staged_dot<A, W>(tile, args, range, std::size_t{blockIdx.x} * kFusedRows, live, acc);
        if (!live) return;
    } else {
        if (!live) return;
        cuda_core::pdl_wait();
        row_weight_dot<A, W, TilesM, Group6, TightMixed, PostScale>(tile, args, range, acc);
    }
    constexpr bool fp8_activation = A == lp::Format::fp8_e4m3;
#pragma unroll
    for (unsigned m = 0U; m < TilesM; ++m) {
#pragma unroll
        for (unsigned slot = 0U; slot < 4U; ++slot) {
            const auto row = tile.m + m * kTileM + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
            if (row >= args.m || col >= args.n) continue;
            if (splits == 1U)
                store_mixed<TilesM != 1U || fp8_activation || TightMixed, Group6, fp8_activation>(
                    args, contract, epilogue, softcap, row, col, acc[m][slot]);
            else partials[(split * args.m + row) * args.n + col] = acc[m][slot];
        }
    }
#else
    (void)args;
    (void)contract;
    (void)n_tiles;
    (void)tiles_or_split_width;
    (void)splits;
    (void)partials;
    (void)epilogue;
    (void)softcap;
    __trap();
#endif
}

template <bool Group6 = false, bool Fp8Activation = false, bool TightMixed = false>
__global__ void row_weight_reduce(lp::GemmQArgs args, lp::GemmQContract contract, std::size_t splits,
                                  const float* partials, lp::RowWeightEpilogue epilogue, float softcap) {
    const auto cell = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto cells = args.m * args.n;
    if (cell >= cells) return;
    cuda_core::pdl_trigger();
    cuda_core::pdl_wait();
    float dot = partials[cell];
    for (std::size_t split = 1U; split < splits; ++split)
        dot = __fadd_rn(dot, partials[split * cells + cell]);
    store_mixed<Fp8Activation || TightMixed, Group6, Fp8Activation>(args, contract, epilogue, softcap,
        cell / args.n, cell % args.n, dot);
}

// For shapes with enough output tiles, one CTA finishes a tile using the
// same K partitions and ascending sum as the global scratch path.
template <lp::Format A, lp::Format W, bool Group6, bool TightMixed = false, bool PostScale = false>
__global__ void row_weight_local_split(const __grid_constant__ LocalRowWeightBatch jobs, lp::GemmQContract contract,
                                       lp::RowWeightEpilogue epilogue, float softcap) {
    unsigned index = 0U;
    while (index + 1U < jobs.count && blockIdx.x >= jobs.members[index + 1U].first_tile) ++index;
    const auto& job = jobs.members[index];
    const auto args = job.args;
    const auto splits = job.splits;
    const unsigned split = threadIdx.x / kWarpSize;
    const unsigned lane = threadIdx.x % kWarpSize;
    const WarpTile tile{std::size_t{blockIdx.y} * kTileM,
        std::size_t{blockIdx.x - job.first_tile} * kTileN, lane / 4U, lane % 4U};
    const lp::RowWeightPlan plan{args.m, args.n, args.k, splits, 0U};
    cuda_core::pdl_trigger();
    cuda_core::pdl_wait();
    float acc[1][4]{};
    if (split < splits) row_weight_dot<A, W, 1U, Group6, TightMixed, PostScale>(tile, args, plan.range(split), acc);
    __shared__ float dots[lp::kTensorAttentionMaxSplits][4][kWarpSize];
    if (splits > 1U) {
        if (split < splits) {
#pragma unroll
            for (unsigned slot = 0U; slot < 4U; ++slot) dots[split][slot][lane] = acc[0][slot];
        }
        __syncthreads();
    }
    if (split != 0U) return;
    constexpr bool fp8 = A == lp::Format::fp8_e4m3;
#pragma unroll
    for (unsigned slot = 0U; slot < 4U; ++slot) {
        const auto row = tile.m + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
        if (row >= args.m || col >= args.n) continue;
        float dot = acc[0][slot];
        for (std::size_t s = 1U; s < splits; ++s) dot = __fadd_rn(dot, dots[s][slot][lane]);
        store_mixed<fp8 || TightMixed, Group6, fp8>(args, contract, epilogue, softcap, row, col, dot);
    }
}

template <class Tile>
__global__ void row_weight_a8(lp::GemmQArgs args, lp::GemmQContract contract, std::size_t m_tiles,
                              lp::RowWeightEpilogue epilogue, float softcap) {
    const auto index = std::size_t{blockIdx.x} * kWarpsPerBlock + threadIdx.x / kWarpSize;
    // Nearby warps consume the same weight tile for different activation rows.
    const auto column = (index / m_tiles) * kTileN;
    if (column >= args.n) return;
    const auto row = (index % m_tiles) * kTileM;
    cuda_core::pdl_trigger();
    cuda_core::pdl_wait();
    store_gemm_tile<Tile>(args, contract, row, column,
        [&](std::size_t m, std::size_t n, float value) {
            store_output(args.output, contract.output, m, n, finish_row_weight(value, epilogue, softcap));
        });
}

template <class... KArgs, class... Args>
cudaError_t dispatch_mixed(bool pdl, void (*kernel)(KArgs...), dim3 grid, unsigned threads, cudaStream_t stream,
                            Args... args) {
    if (pdl) return cuda_core::launch_pdl(kernel, grid, dim3(threads), stream, args...);
    void* values[] = {static_cast<void*>(&args)...};
    return cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, dim3(threads), values, 0U, stream);
}

} // namespace detail

struct Q6P32ScalarMatrix {
    q6p::Tensor weights;

    __device__ float load(std::size_t row, unsigned column) const {
        const lp::OperandView view{.data = weights.base, .row_stride_bytes = q6p::q6p32_bytes(1U, weights.cols)};
        const auto group = detail::group6_pair(view, row, weights.cols, column);
        const auto bits = group.bf16((column % 32U) & ~1U);
        return __uint_as_float((column % 2U == 0U ? bits : bits >> 16U) << 16U);
    }
};

struct RowWeightLaunch {
    using Producer = void (*)(lp::GemmQArgs, lp::GemmQContract, std::size_t, std::size_t, std::size_t, float*,
                              lp::RowWeightEpilogue, float);
    using LocalProducer = void (*)(LocalRowWeightBatch, lp::GemmQContract, lp::RowWeightEpilogue, float);
    Producer producer{};
    lp::GemmQContract contract{};
    lp::RowWeightPlan plan{};
    bool pdl{};
    Producer reuse_producer{};
    unsigned reuse_min_blocks{};
    bool group6{};
    bool fp8_activation{};
    LocalProducer local_producer{};
    unsigned local_min_blocks{};
    bool tight_mixed{};
    detail::W6Scale w6_decode{};  // TilesM = 1 producer and local split (decode tiles)
    detail::W6Scale w6_wide{};    // TilesM = 2 reuse producer (wider M, C64 regime)
};

// Keep the pack identity and image generation alongside this body identity.
// PDL changes ordering between launches, while the arithmetic is identical.
inline std::string row_weight_execution_identity(const RowWeightLaunch& launch, lp::RowWeightEpilogue epilogue) {
    if (!launch.producer || !launch.plan) return {};
    using enum lp::Format;
    const auto& contract = launch.contract;
    using detail::W6Scale;
    const std::string_view w = !launch.group6 ? (contract.b.format == int8 ? "int8" : "e4m3") :
        launch.w6_decode == W6Scale::post ? (launch.w6_wide == W6Scale::post ? "q6p32-post" : "q6p32-post-decode") :
        launch.w6_wide == W6Scale::post ? "q6p32-post-wide" : "q6p32";
    const std::string_view a = lp::format_info(contract.a.format).name;
    const std::string_view out = lp::format_info(contract.output).name;
    const std::string_view tail = epilogue == lp::RowWeightEpilogue::bf16_softcap ? "bf16-softcap" :
        epilogue == lp::RowWeightEpilogue::bf16 ? "bf16" : "raw";
    const bool fused_a16 = launch.tight_mixed && contract.a.format == fp32;
    return (fused_a16 ? "row-mma-splitk-fused-a16@1/" : "row-mma-splitk@1/") + std::string(w) + "/" + std::string(a) + "/" + std::string(out) +
           "/" + std::string(tail) + "/" + std::to_string(launch.plan.k) + "/" + std::to_string(launch.plan.splits);
}

namespace detail {
inline auto row_weight_reducer(bool group6, bool fp8_activation, bool tight_mixed) {
    if (tight_mixed) return row_weight_reduce<false, false, true>;
    if (fp8_activation) return row_weight_reduce<false, true>;
    return group6 ? row_weight_reduce<true> : row_weight_reduce<>;
}

inline cudaError_t bind_row_weight_kernels(const lp::GemmQContract& contract, lp::RowWeightPlan plan,
    lp::DeviceCaps caps, bool request_pdl, RowWeightLaunch& output, unsigned reuse_min_blocks,
    RowWeightLaunch::Producer producer, RowWeightLaunch::Producer reuse, bool group6 = false,
    bool fp8_activation = false, RowWeightLaunch::LocalProducer local = nullptr, unsigned local_min_blocks = 0U,
    bool tight_mixed = false) {
    cudaFuncAttributes image{};
    if (const auto error = cudaFuncGetAttributes(&image, producer); error != cudaSuccess) return error;
    if (image.ptxVersion < (fp8_activation ? 89 : 80)) return cudaErrorNotSupported;
    bool pdl = request_pdl && image.ptxVersion >= 90 && cuda_core::pdl_enabled() &&
               (caps.family == lp::InstructionFamily::nv_wgmma || caps.family == lp::InstructionFamily::nv_blackwell);
    if (pdl && plan.splits > 1U) {
        if (const auto error = cudaFuncGetAttributes(&image, row_weight_reducer(group6, fp8_activation, tight_mixed)); error != cudaSuccess)
            return error;
        pdl = image.ptxVersion >= 90;
    }
    if (reuse) {
        if (const auto error = cudaFuncGetAttributes(&image, reuse); error != cudaSuccess) return error;
        if (image.ptxVersion < (pdl ? 90 : 80)) reuse = nullptr;
    }
    if (local) {
        if (const auto error = cudaFuncGetAttributes(&image, local); error != cudaSuccess) return error;
        if (image.ptxVersion < (pdl ? 90 : fp8_activation ? 89 : 80)) local = nullptr;
    }
    output = {producer, contract, plan, pdl, reuse, reuse_min_blocks, group6, fp8_activation, local, local_min_blocks, tight_mixed};
    return cudaSuccess;
}
} // namespace detail

// Bind the operation and image outside stream capture. A mixed body requires
// the actual A16 matrix class, even when the device also advertises INT8/FP8.
inline cudaError_t prepare_row_weight(const lp::GemmQContract& contract, lp::RowWeightPlan plan, bool request_pdl,
                                      RowWeightLaunch& output, unsigned reuse_min_blocks = 0U) {
    const auto matrix = lp::row_weight_matrix(contract);
    if (matrix == lp::MatrixClass::none) return cudaErrorNotSupported;
    if (!plan || lp::row_weight_plan(plan.m, plan.n, plan.k, plan.splits) != plan) return cudaErrorInvalidValue;
    lp::DeviceCaps caps{};
    if (const auto error = gemm_q_device(caps); error != cudaSuccess) return error;
    if (!caps.supports(matrix)) return cudaErrorNotSupported;
    using enum lp::Format;
    using detail::row_weight_produce;
    const auto select = [&]<unsigned TilesM>() -> RowWeightLaunch::Producer {
        if (matrix == lp::MatrixClass::bf16)
            return contract.b.format == int8 ? row_weight_produce<bf16, int8, TilesM> :
                                              row_weight_produce<bf16, fp8_e4m3, TilesM>;
        return contract.b.format == int8 ? row_weight_produce<fp16, int8, TilesM> :
                                          row_weight_produce<fp16, fp8_e4m3, TilesM>;
    };
    return detail::bind_row_weight_kernels(contract, plan, caps, request_pdl, output, reuse_min_blocks,
        select.template operator()<1U>(), reuse_min_blocks == 0U ? nullptr : select.template operator()<2U>());
}

// Resident row images have naturally aligned codes, activation storage and
// FP32 scales. The generic launch continues to accept strided operands.
// reuse_min_blocks != 0 also binds the TilesM = 2 producer on the staged (BF16 activation) launch: 17..32 rows read
// each code row once per M-tile pair instead of once per M tile, with every row's K loop, MMA and epilogue unchanged.
inline cudaError_t prepare_tight_row_weight(const lp::GemmQContract& contract, lp::RowWeightPlan plan,
    lp::DeviceCaps caps, bool request_pdl, RowWeightLaunch& output, unsigned local_min_blocks,
    unsigned reuse_min_blocks = 0U) {
    using enum lp::Format;
    const bool fused = contract.a == lp::Operand{fp32};
    if ((!fused && contract.a != lp::Operand{bf16}) || contract.output != fp32 ||
        (contract.b != lp::int8_row_weight && contract.b != lp::e4m3_row_weight) ||
        !caps.supports(lp::MatrixClass::bf16)) return cudaErrorNotSupported;
    if (!plan || lp::row_weight_plan(plan.m, plan.n, plan.k, plan.splits) != plan ||
        plan.k % plan.splits != 0U || plan.k / plan.splits % 16U != 0U ||
        (fused && (plan.m > lp::kTensorW8A16MaxRows || plan.splits > lp::kTensorAttentionMaxSplits)))
        return cudaErrorInvalidValue;
    const auto bind = [&]<lp::Format A, lp::Format W>() {
        RowWeightLaunch::Producer reuse = nullptr;
        if constexpr (A == bf16)
            if (reuse_min_blocks != 0U) reuse = detail::row_weight_produce<A, W, 2U, false, true>;
        return detail::bind_row_weight_kernels(contract, plan, caps, request_pdl, output, reuse ? reuse_min_blocks : 0U,
            detail::row_weight_produce<A, W, 1U, false, true>, reuse, false, false,
            local_min_blocks == 0U ? nullptr : detail::row_weight_local_split<A, W, false, true>,
            local_min_blocks, true);
    };
    const auto select = [&]<lp::Format W>() {
        return fused ? bind.template operator()<fp32, W>() : bind.template operator()<bf16, W>();
    };
    return contract.b == lp::int8_row_weight ? select.template operator()<int8>() : select.template operator()<fp8_e4m3>();
}

// W6 scale policy per regime. The default (pre, pre) is the EXACT contract and binds the unchanged kernels.
struct W6ScalePolicy {
    detail::W6Scale decode = detail::W6Scale::pre;
    detail::W6Scale wide = detail::W6Scale::pre;
};

inline cudaError_t prepare_q6p_row_weight(lp::RowWeightPlan plan, lp::DeviceCaps caps, bool request_pdl,
    RowWeightLaunch& output, unsigned reuse_min_blocks, bool fuse_activation = false, unsigned local_min_blocks = 0U,
    W6ScalePolicy policy = {}) {
    if (!plan || plan.k % plan.splits != 0U || plan.k / plan.splits % 32U != 0U ||
        lp::row_weight_plan(plan.m, plan.n, plan.k, plan.splits) != plan) return cudaErrorInvalidValue;
    if (!caps.supports(lp::MatrixClass::bf16)) return cudaErrorNotSupported;
    using detail::row_weight_produce;
    using enum lp::Format;
    using detail::W6Scale;
    const bool post_decode = policy.decode == W6Scale::post, post_wide = policy.wide == W6Scale::post;
    const auto bind = [&]<lp::Format Input>() {
        // A runtime constant: MSVC cannot evaluate the defaulted operand scale (Operand::scales) of this contract in a
        // constant expression (C2131). Same value; the contract is only a host argument.
        const lp::GemmQContract contract{.a = {Input}, .output = fp32};
        const auto status = detail::bind_row_weight_kernels(contract, plan, caps, request_pdl, output, reuse_min_blocks,
            post_decode ? row_weight_produce<Input, bf16, 1U, true, false, true> : row_weight_produce<Input, bf16, 1U, true>,
            reuse_min_blocks == 0U ? nullptr :
                post_wide ? row_weight_produce<Input, bf16, 2U, true, false, true> : row_weight_produce<Input, bf16, 2U, true>,
            true, false,
            local_min_blocks == 0U ? nullptr :
                post_decode ? detail::row_weight_local_split<Input, bf16, true, false, true> :
                              detail::row_weight_local_split<Input, bf16, true>,
            local_min_blocks);
        output.w6_decode = policy.decode;
        output.w6_wide = output.reuse_producer ? policy.wide : W6Scale::pre;
        return status;
    };
    return fuse_activation ? bind.template operator()<fp32>() : bind.template operator()<bf16>();
}

inline cudaError_t prepare_fp8_attention(lp::RowWeightPlan plan, lp::DeviceCaps caps, bool request_pdl,
                                        RowWeightLaunch& output, unsigned reuse_min_blocks, unsigned local_min_blocks) {
    if (!plan || lp::row_weight_plan(plan.m, plan.n, plan.k, plan.splits) != plan ||
        plan.k % plan.splits != 0U || plan.k / plan.splits % 32U != 0U) return cudaErrorInvalidValue;
    if (!caps.supports(lp::MatrixClass::fp8_e4m3)) return cudaErrorNotSupported;
    constexpr lp::GemmQContract contract{.a = lp::e4m3_row_weight, .b = lp::e4m3_row_weight,
                                         .output = lp::Format::fp32};
    [[maybe_unused]] constexpr auto fp8 = lp::Format::fp8_e4m3;  // MSVC C4189: read only as a template argument
    return detail::bind_row_weight_kernels(contract, plan, caps, request_pdl, output, reuse_min_blocks,
        detail::row_weight_produce<fp8, fp8>,
        reuse_min_blocks == 0U ? nullptr : detail::row_weight_produce<fp8, fp8, 2U>, false, true,
        local_min_blocks == 0U ? nullptr : detail::row_weight_local_split<fp8, fp8, false>, local_min_blocks);
}

struct RowWeightA8Launch {
    using Producer = void (*)(lp::GemmQArgs, lp::GemmQContract, std::size_t, lp::RowWeightEpilogue, float);
    using TiledProducer = void (*)(lp::GemmQArgs, unsigned, lp::RowWeightEpilogue, float);
    Producer producer{};
    lp::GemmQContract contract{};
    bool pdl{}, tight{};
    TiledProducer tiled{};
    using TiledBatch = void (*)(detail::WideRowWeightBatch, lp::RowWeightEpilogue);
    TiledBatch tiled_batch{};
};

inline cudaError_t prepare_row_weight_a8(lp::Operand weights, unsigned width, bool request_pdl,
                                       RowWeightA8Launch& output, bool group = false) {
    using enum lp::Format;
    RowWeightA8Launch::Producer producer{};
    auto mode = lp::Accumulate::fp32;
    int minimum_image = 89;
    const bool tight = width != 0U && width % 32U == 0U;
    if (weights == lp::int8_row_weight) {
        producer = tight ? detail::row_weight_a8<detail::Int8Tile<false, int8, int8, true>>
                         : detail::row_weight_a8<detail::Int8Tile<false>>;
        mode = lp::Accumulate::i32_then_fp32;
        minimum_image = 80;
    } else if (weights == lp::e4m3_row_weight) {
        producer = tight ? detail::row_weight_a8<detail::Fp8Tile<fp8_e4m3, fp8_e4m3, true>>
                         : detail::row_weight_a8<detail::Fp8Tile<fp8_e4m3, fp8_e4m3>>;
    } else {
        return cudaErrorNotSupported;
    }
    const lp::GemmQContract contract{.a = weights, .b = weights, .accumulate = mode, .output = fp32};
    cudaFuncAttributes image{};
    if (const auto status = cudaFuncGetAttributes(&image, producer); status != cudaSuccess) return status;
    if (image.ptxVersion < minimum_image) return cudaErrorNotSupported;
    RowWeightA8Launch::TiledProducer tiled{};
    if (tight && image.binaryVersion >= 120 && image.ptxVersion >= 120) {
        tiled = weights == lp::int8_row_weight ? detail::row_weight_a8_tiled<int8> : detail::row_weight_a8_tiled<fp8_e4m3>;
        if (const auto status = cudaFuncGetAttributes(&image, tiled); status != cudaSuccess) return status;
        if (image.binaryVersion < 120 || image.ptxVersion < 120) tiled = nullptr;
    }
    RowWeightA8Launch::TiledBatch batch{};
    if (group && tiled && weights == lp::e4m3_row_weight) batch = detail::row_weight_a8_tiled_batch<fp8_e4m3>;
    output = {producer, contract, request_pdl && image.ptxVersion >= 90, tight, tiled, batch};
    return cudaSuccess;
}

inline cudaError_t bind_row_weight_a8_args(const RowWeightA8Launch& launch, lp::GemmQArgs& args,
                                          lp::RowWeightEpilogue epilogue, float softcap) {
    const auto& contract = launch.contract;
    if (!launch.producer || args.m == 0U || args.n == 0U || args.k == 0U ||
        (contract.b == lp::int8_row_weight && !detail::int8_dot_fits(contract, args.k)) ||
        !detail::bind_args(contract, args) ||
        (epilogue == lp::RowWeightEpilogue::bf16_softcap && (!(softcap > 0.0F) || !std::isfinite(softcap))))
        return cudaErrorInvalidValue;
    if (launch.tight) {
        const auto aligned_row = [width = args.k](lp::OperandView view) {
            return view.column_stride_bytes == 1U && view.row_stride_bytes == width &&
                view.scale_row_stride_bytes == sizeof(float) &&
                reinterpret_cast<std::uintptr_t>(view.data) % sizeof(std::uint32_t) == 0U &&
                reinterpret_cast<std::uintptr_t>(view.scales) % alignof(float) == 0U;
        };
        if (args.k % 32U != 0U || !aligned_row(args.a) || !aligned_row(args.b))
            return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

inline cudaError_t enqueue_row_weight_a8(const RowWeightA8Launch& launch, lp::GemmQArgs args, cudaStream_t stream,
    lp::RowWeightEpilogue epilogue, float softcap) {
    const auto& contract = launch.contract;
    if (const auto status = bind_row_weight_a8_args(launch, args, epilogue, softcap); status != cudaSuccess) return status;
    constexpr std::size_t max_grid = 0x7fffffffU;
    if (launch.tiled && args.m > lp::kTensorW8A16MaxRows &&
        args.output.row_stride_bytes % alignof(float) == 0U &&
        reinterpret_cast<std::uintptr_t>(args.output.data) % alignof(float) == 0U) {
        const auto n_tiles = detail::ceil_div(args.n, detail::kWideRowTile);
        const auto m_tiles = detail::ceil_div(args.m, detail::kWideRowTile);
        if (m_tiles > max_grid / n_tiles) return cudaErrorInvalidValue;
        return detail::dispatch_mixed(launch.pdl, launch.tiled, static_cast<unsigned>(m_tiles * n_tiles),
            detail::kWideRowThreads, stream, args, static_cast<unsigned>(n_tiles), epilogue, softcap);
    }
    const auto n_tiles = detail::ceil_div(args.n, detail::kTileN);
    const auto m_tiles = detail::ceil_div(args.m, detail::kTileM);
    if (m_tiles > max_grid * detail::kWarpsPerBlock / n_tiles) return cudaErrorInvalidValue;
    const auto blocks = static_cast<unsigned>(detail::ceil_div(m_tiles * n_tiles, detail::kWarpsPerBlock));
    return detail::dispatch_mixed(launch.pdl, launch.producer, blocks, detail::kWarpsPerBlock * detail::kWarpSize,
                                  stream, args, contract, m_tiles, epilogue, softcap);
}

// The owner supplies disjoint device buffers and enough scratch for every
// concurrent launch. The reducer applies the output scale once, in FP32,
// before the requested boundary. Only live outputs are written.
inline cudaError_t enqueue_bound_row_weight(const RowWeightLaunch& launch, lp::GemmQArgs args,
    std::span<float> scratch, cudaStream_t stream, lp::RowWeightEpilogue epilogue, float softcap) {
    const auto& plan = launch.plan;
    if (!plan || args.m != plan.m || args.n != plan.n || args.k != plan.k ||
        scratch.size() < plan.scratch_bytes / sizeof(float) ||
        (plan.scratch_bytes != 0U &&
         (!scratch.data() || reinterpret_cast<std::uintptr_t>(scratch.data()) % alignof(float) != 0U ||
          plan.scratch_bytes > std::numeric_limits<std::uintptr_t>::max() -
                                   reinterpret_cast<std::uintptr_t>(scratch.data())))) return cudaErrorInvalidValue;
    if (epilogue == lp::RowWeightEpilogue::bf16_softcap) {
        if (launch.contract.output != lp::Format::fp32 || !(softcap > 0.0F) || !std::isfinite(softcap))
            return cudaErrorInvalidValue;
    } else if (epilogue != lp::RowWeightEpilogue::raw && epilogue != lp::RowWeightEpilogue::bf16) {
        return cudaErrorInvalidValue;
    }
    constexpr std::size_t max_grid = 0x7fffffffU;
    constexpr unsigned reduce_threads = 256U;
    const auto n_tiles = detail::ceil_div(args.n, detail::kTileN);
    auto m_tiles = detail::ceil_div(args.m, detail::kTileM);
    if (launch.local_producer && plan.splits > 1U && plan.splits <= lp::kTensorAttentionMaxSplits && m_tiles == 1U &&
        n_tiles >= launch.local_min_blocks && n_tiles <= max_grid) {
        const LocalRowWeightBatch job{{{args, 0U, static_cast<unsigned>(plan.splits)}}, 1U};
        return detail::dispatch_mixed(launch.pdl, launch.local_producer, static_cast<unsigned>(n_tiles),
            static_cast<unsigned>(plan.splits) * detail::kWarpSize, stream, job, launch.contract, epilogue, softcap);
    }
    const auto grid_tile_limit = max_grid * detail::kWarpsPerBlock / n_tiles / plan.splits;
    const auto paired = detail::ceil_div(m_tiles, 2U);
    const auto activation_bytes = lp::format_info(launch.contract.a.format).block_bytes;
    const bool aligned = launch.contract.output == lp::Format::fp32 &&
        args.k % plan.splits == 0U && args.k / plan.splits % 16U == 0U &&
        args.a.column_stride_bytes == activation_bytes && args.a.row_stride_bytes % 4U == 0U &&
        reinterpret_cast<std::uintptr_t>(args.a.data) % 4U == 0U &&
        (launch.group6 || (args.b.column_stride_bytes == 1U &&
         args.b.row_stride_bytes % 2U == 0U && reinterpret_cast<std::uintptr_t>(args.b.data) % 2U == 0U &&
         args.b.scale_row_stride_bytes % 4U == 0U && reinterpret_cast<std::uintptr_t>(args.b.scales) % 4U == 0U)) &&
        args.output.row_stride_bytes % 4U == 0U && reinterpret_cast<std::uintptr_t>(args.output.data) % 4U == 0U;
    const bool reuse = launch.reuse_producer && aligned && m_tiles > 1U && paired <= grid_tile_limit &&
        detail::ceil_div(paired * n_tiles * plan.splits, detail::kWarpsPerBlock) >= launch.reuse_min_blocks;
    if (reuse) m_tiles = paired;
    if (m_tiles > grid_tile_limit) return cudaErrorInvalidValue;
    const auto tiles = m_tiles * n_tiles;
    const auto producer_blocks = detail::ceil_div(tiles * plan.splits, detail::kWarpsPerBlock);
    const auto reduce_blocks = detail::ceil_div(args.m * args.n, reduce_threads);
    if (plan.splits > 1U && reduce_blocks > max_grid) return cudaErrorInvalidValue;
    const auto producer = reuse ? launch.reuse_producer : launch.producer;
    const bool fused_a16 = launch.tight_mixed && launch.contract.a.format == lp::Format::fp32;
    // One M tile. Assign K partitions to grid.y and pass their equal width
    // so the producer indexes N tiles and K ranges without division.
    const auto grid = fused_a16
        ? dim3(static_cast<unsigned>(detail::ceil_div(n_tiles, detail::kWarpsPerBlock)), static_cast<unsigned>(plan.splits))
        : dim3(static_cast<unsigned>(producer_blocks));
    const auto status = detail::dispatch_mixed(launch.pdl, producer, grid,
        detail::kWarpsPerBlock * detail::kWarpSize, stream, args, launch.contract, n_tiles,
        fused_a16 ? args.k / plan.splits : tiles, plan.splits, scratch.data(), epilogue, softcap);
    if (status != cudaSuccess || plan.splits == 1U) return status;
    const auto reduce = detail::row_weight_reducer(launch.group6, launch.fp8_activation, launch.tight_mixed);
    return detail::dispatch_mixed(launch.pdl, reduce, static_cast<unsigned>(reduce_blocks),
        reduce_threads, stream, args, launch.contract, plan.splits, static_cast<const float*>(scratch.data()),
        epilogue, softcap);
}

inline bool bind_fp8_attention_args(const RowWeightLaunch& launch, lp::RowWeightPlan plan, lp::GemmQArgs& args) {
    if (!plan || args.k % plan.splits != 0U || args.k / plan.splits % 32U != 0U ||
        !detail::bind_args(launch.contract, args)) return false;
    const auto tight = [width = args.k](lp::OperandView view) {
        return view.column_stride_bytes == 1U && view.row_stride_bytes == width &&
            view.scale_row_stride_bytes == sizeof(float) &&
            reinterpret_cast<std::uintptr_t>(view.data) % sizeof(std::uint32_t) == 0U &&
            reinterpret_cast<std::uintptr_t>(view.scales) % alignof(float) == 0U;
    };
    return tight(args.a) && tight(args.b) && args.output.row_stride_bytes % alignof(float) == 0U &&
        reinterpret_cast<std::uintptr_t>(args.output.data) % alignof(float) == 0U;
}

inline cudaError_t enqueue_fp8_attention(const RowWeightLaunch& launch, lp::GemmQArgs args,
    std::span<float> scratch, cudaStream_t stream, lp::RowWeightEpilogue epilogue, float softcap) {
    if (!launch.fp8_activation || !launch.producer) return cudaErrorNotSupported;
    if (!bind_fp8_attention_args(launch, launch.plan, args)) return cudaErrorInvalidValue;
    return enqueue_bound_row_weight(launch, args, scratch, stream, epilogue, softcap);
}

inline bool bind_tight_row_weight_args(const RowWeightLaunch& launch, lp::RowWeightPlan plan, lp::GemmQArgs& args) {
    if (!plan || args.k % plan.splits != 0U || args.k / plan.splits % 16U != 0U ||
        !detail::bind_args(launch.contract, args)) return false;
    const auto aligned = [](const void* ptr, unsigned bytes) {
        return reinterpret_cast<std::uintptr_t>(ptr) % bytes == 0U;
    };
    const bool fused = launch.contract.a.format == lp::Format::fp32;
    const unsigned pair_bytes = fused ? sizeof(float2) : sizeof(std::uint32_t);
    // The fused body stages 16-byte code chunks (detail::fused_a16_staged_dot).
    const unsigned code_bytes = fused ? 16U : 2U;
    return args.a.column_stride_bytes == pair_bytes / 2U && args.a.row_stride_bytes % pair_bytes == 0U &&
        aligned(args.a.data, pair_bytes) && args.b.column_stride_bytes == 1U &&
        args.b.row_stride_bytes % code_bytes == 0U && aligned(args.b.data, code_bytes) &&
        args.b.scale_row_stride_bytes % 4U == 0U && aligned(args.b.scales, 4U) &&
        args.output.row_stride_bytes % 4U == 0U && aligned(args.output.data, 4U);
}

inline cudaError_t enqueue_row_weight(const RowWeightLaunch& launch, const lp::Resolution<lp::GemmQContract>& resolution,
                                      lp::GemmQArgs args, std::span<float> scratch, cudaStream_t stream,
                                      lp::RowWeightEpilogue epilogue = lp::RowWeightEpilogue::raw, float softcap = 0.0F) {
    if (launch.group6 || resolution.body != lp::Body::native || resolution.candidate.contract != launch.contract ||
        resolution.candidate.matrix != lp::row_weight_matrix(launch.contract) || !launch.producer ||
        resolution.candidate.minimum_tier == lp::Tier::exact) return cudaErrorNotSupported;
    const auto& plan = launch.plan;
    if (!plan || args.m != plan.m || args.n != plan.n || args.k != plan.k ||
        !(launch.tight_mixed ? bind_tight_row_weight_args(launch, plan, args) : detail::bind_args(launch.contract, args)))
        return cudaErrorInvalidValue;
    return enqueue_bound_row_weight(launch, args, scratch, stream, epilogue, softcap);
}

inline cudaError_t enqueue_fused_a16_row_weight(const RowWeightLaunch& launch, lp::GemmQArgs args,
    std::span<float> scratch, cudaStream_t stream, lp::RowWeightEpilogue epilogue, float softcap) {
    if (!launch.tight_mixed || launch.contract.a.format != lp::Format::fp32 || !launch.producer)
        return cudaErrorNotSupported;
    const auto& plan = launch.plan;
    if (args.m > lp::kTensorW8A16MaxRows || plan.splits > lp::kTensorAttentionMaxSplits ||
        args.m != plan.m || args.n != plan.n || args.k != plan.k ||
        !bind_tight_row_weight_args(launch, plan, args)) return cudaErrorInvalidValue;
    return enqueue_bound_row_weight(launch, args, scratch, stream, epilogue, softcap);
}

inline bool bind_q6p_row_weight_args(const RowWeightLaunch& launch, lp::RowWeightPlan plan, q6p::Tensor weights,
                                     lp::GemmQArgs& args) {
    lp::operand::Bound a;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!plan || args.m != plan.m || args.n != plan.n || args.k != plan.k || args.n > max / sizeof(float) ||
        plan.k % plan.splits != 0U || plan.k / plan.splits % 32U != 0U ||
        weights.rows != args.n || weights.cols != args.k || weights.kind != q6p::Kind::q6p32 ||
        !weights.base || reinterpret_cast<std::uintptr_t>(weights.base) % 4U != 0U ||
        !args.output.data || !detail::bind_output_stride(args.output, args.n * sizeof(float), args.m) ||
        !lp::operand::bind(launch.contract.a, args.a, args.m, args.k, a)) return false;
    if (launch.contract.a.format == lp::Format::fp32 && (a.view.column_stride_bytes != sizeof(float) ||
        a.view.row_stride_bytes % alignof(float) != 0U ||
        reinterpret_cast<std::uintptr_t>(a.view.data) % alignof(float) != 0U)) return false;
    args.a = a.view;
    args.b = {.data = weights.base, .row_stride_bytes = q6p::q6p32_bytes(1U, weights.cols)};
    return true;
}

inline cudaError_t enqueue_q6p_row_weight(const RowWeightLaunch& launch, q6p::Tensor weights, lp::GemmQArgs args,
    std::span<float> scratch, cudaStream_t stream, lp::RowWeightEpilogue epilogue, float softcap) {
    if (!launch.group6 || !launch.producer) return cudaErrorNotSupported;
    if (!bind_q6p_row_weight_args(launch, launch.plan, weights, args)) return cudaErrorInvalidValue;
    return enqueue_bound_row_weight(launch, args, scratch, stream, epilogue, softcap);
}

// Each member keeps its own output extent and K partitions. The row
// dimension is common to the batch.
inline cudaError_t enqueue_row_weight_a8_batch(const RowWeightA8Launch& launch, detail::WideRowWeightBatch batch,
                                               unsigned columns, unsigned rows, cudaStream_t stream,
                                               lp::RowWeightEpilogue epilogue) {
    const auto m_tiles = detail::ceil_div(rows, detail::kWideRowTile);
    return detail::dispatch_mixed(launch.pdl, launch.tiled_batch, dim3(columns, static_cast<unsigned>(m_tiles)),
        detail::kWideRowThreads, stream, batch, epilogue);
}
inline cudaError_t enqueue_local_row_weight_batch(const RowWeightLaunch& launch, LocalRowWeightBatch jobs,
                                                   unsigned tiles, unsigned splits, cudaStream_t stream,
                                                   lp::RowWeightEpilogue epilogue, unsigned m_tiles = 1U) {
    return detail::dispatch_mixed(launch.pdl, launch.local_producer, dim3(tiles, m_tiles),
                                  splits * detail::kWarpSize, stream, jobs, launch.contract, epilogue, 0.0F);
}

// Mixed and fixed-storage fallback share the usual resolved GEMM entry
// point. A fused head boundary is available on the mixed producer/reducer.
inline cudaError_t gemm_q_enqueue(const lp::Resolution<lp::GemmQContract>& resolution, lp::GemmQArgs args,
                                  cudaStream_t stream, const RowWeightLaunch& mixed, std::span<float> scratch,
                                  lp::RowWeightEpilogue epilogue = lp::RowWeightEpilogue::raw, float softcap = 0.0F) {
    if (resolution.body == lp::Body::native && lp::row_weight_matrix(resolution.candidate.contract) != lp::MatrixClass::none)
        return enqueue_row_weight(mixed, resolution, args, scratch, stream, epilogue, softcap);
    if (epilogue != lp::RowWeightEpilogue::raw) return cudaErrorNotSupported;
    return gemm_q_enqueue(resolution, args, stream);
}

} // namespace strix::cuda::core::lowprec
