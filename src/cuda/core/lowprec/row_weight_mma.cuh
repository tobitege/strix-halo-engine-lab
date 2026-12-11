#pragma once

#include "../common.cuh"
#include "strix/head_argmax.hpp"
#include "../dense/row_weight_tile.cuh"
#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/tensor_projection.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace strix::cuda::core::lowprec {

// Row-band W8A8 projection for wide rows (M > kTensorW8A16MaxRows): per-row scaled 8-bit activation codes times
// per-row scaled 8-bit weight codes on m16n8k32 tensor cores. The element type is the trait: e4m3 accumulates in FP32,
// INT8 in INT32. One CTA of four warps (2 x 2) owns a BM x 64 output tile; BM follows the live row band
// (lowprec::tensor_w8a8_band_rows), so one staged weight panel serves up to 128 activation rows. Panels of 64 code
// bytes stream through a multi-stage cp.async ring; the prologue weight stages are issued before the PDL wait (the
// resident weights are constant, the activation codes and scales come from the preceding quantiser). Every output
// element runs the K32 MMA chain in ascending K and the scale epilogue of project_row_weight_a8_tile, so the band
// height and the stage count are scheduling only.
namespace detail {

template <unsigned BM>
struct RowBandTile {
    static_assert(BM == 32U || BM == 64U || BM == 128U);
    static constexpr unsigned kCols = lp::kTensorW8A8BandCols;
    static constexpr unsigned kK = 64U;              // code bytes of one row per stage
    static constexpr unsigned kPitch = kK + 16U;     // padded row: each eight-row ldmatrix phase covers 32 banks
    static constexpr unsigned kStages = BM == 128U ? 3U : 4U;
    static constexpr unsigned kThreads = 128U;
    static constexpr unsigned kWarpRows = BM / 2U;
    static constexpr unsigned kMTiles = kWarpRows / kTileM;
    static constexpr unsigned kNTiles = kCols / 2U / kTileN;
    static_assert(kNTiles % 2U == 0U && kMTiles >= 1U);
    static_assert(std::size_t{kStages} * (BM + kCols) * kPitch <= 48U * 1024U, "static shared memory");
};

// Copy `Rows` rows of 64 code bytes from a tight row-major image (row stride == width). Rows past the live extent
// and bytes past K are zero-filled, so the K32 tail and partial tiles contribute exact zeros.
template <class Tile, unsigned Rows>
__device__ __forceinline__ void band_stage(std::uint8_t (*panel)[Tile::kPitch], const std::uint8_t* base,
    std::size_t row0, std::size_t rows, std::size_t k0, std::size_t width) {
    constexpr unsigned chunks = Tile::kK / 16U;
    static_assert(Rows * chunks % Tile::kThreads == 0U);
#pragma unroll
    for (unsigned i = 0U; i < Rows * chunks / Tile::kThreads; ++i) {
        const unsigned c = threadIdx.x + i * Tile::kThreads;
        const unsigned row = c / chunks, col = c % chunks * 16U;
        const bool live = row0 + row < rows && k0 + col < width;
        const auto* source = live ? base + (row0 + row) * width + k0 + col : base;
        ptx::cp_async16(ptx::smem_addr(&panel[row][col]), source, live ? 16U : 0U);
    }
}

struct RowBandMember {
    lp::GemmQArgs args;
    unsigned end;
    unsigned m_tiles;
};

struct RowBandBatch {
    RowBandMember members[lp::kTensorAttentionGroupMax]{};
};

template <lp::Format Format, unsigned BM, bool Batch = false, bool Pick = false>
__global__ void __launch_bounds__(128U) row_weight_band(
    const __grid_constant__ std::conditional_t<Batch, RowBandBatch, lp::GemmQArgs> work, unsigned m_tiles,
                                                        lp::RowWeightEpilogue epilogue, float softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(Format == lp::Format::int8 || Format == lp::Format::fp8_e4m3);
    using Tile = RowBandTile<BM>;
    constexpr bool fp8 = Format == lp::Format::fp8_e4m3;
    using Acc = std::conditional_t<fp8, float, std::int32_t>;
    // Rows [0, BM) of a stage hold activation codes, rows [BM, BM + 64) weight codes.
    __shared__ __align__(128) std::uint8_t ring[Tile::kStages][BM + Tile::kCols][Tile::kPitch];
    // Adjacent CTAs share one weight panel across the row tiles, so a panel is fetched from DRAM once per band.
    unsigned block = blockIdx.x;
    const lp::GemmQArgs* member_args;
    if constexpr (Batch) {
        unsigned member = 0U;
        while (blockIdx.x >= work.members[member].end) ++member;
        if (member != 0U) block -= work.members[member - 1U].end;
        m_tiles = work.members[member].m_tiles;
        member_args = &work.members[member].args;
    } else {
        member_args = &work;
    }
    const auto& args = *member_args;
    const std::size_t m0 = std::size_t{block % m_tiles} * BM;
    const std::size_t n0 = std::size_t{block / m_tiles} * Tile::kCols;
    const unsigned warp = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
    const unsigned wm = (warp / 2U) * Tile::kWarpRows, wn = (warp % 2U) * (Tile::kCols / 2U);
    const auto* a_codes = static_cast<const std::uint8_t*>(args.a.data);
    const auto* b_codes = static_cast<const std::uint8_t*>(args.b.data);
    const std::size_t k_tiles = (args.k + Tile::kK - 1U) / Tile::kK;

#pragma unroll
    for (unsigned s = 0U; s + 1U < Tile::kStages; ++s)
        if (s < k_tiles) band_stage<Tile, Tile::kCols>(&ring[s][BM], b_codes, n0, args.n, s * Tile::kK, args.k);
    (void)cuda_core::pdl_wait();
    cuda_core::pdl_trigger();
    // Group s holds activation stage s; group 0 also holds every prologue weight stage.
#pragma unroll
    for (unsigned s = 0U; s + 1U < Tile::kStages; ++s) {
        if (s < k_tiles) band_stage<Tile, BM>(&ring[s][0], a_codes, m0, args.m, s * Tile::kK, args.k);
        ptx::cp_async_commit();
    }

    Acc acc[Tile::kMTiles][Tile::kNTiles][4]{};
    for (std::size_t kt = 0U; kt < k_tiles; ++kt) {
        ptx::cp_async_wait<Tile::kStages - 2U>();
        // Stage kt is visible, and every warp has left the slot refilled below (consumed at kt - 1).
        __syncthreads();
        if (const auto next = kt + Tile::kStages - 1U; next < k_tiles) {
            auto& stage = ring[next % Tile::kStages];
            band_stage<Tile, BM>(&stage[0], a_codes, m0, args.m, next * Tile::kK, args.k);
            band_stage<Tile, Tile::kCols>(&stage[BM], b_codes, n0, args.n, next * Tile::kK, args.k);
        }
        ptx::cp_async_commit();
        auto& stage = ring[kt % Tile::kStages];
        const auto live_k = args.k - kt * Tile::kK;
#pragma unroll
        for (unsigned k = 0U; k < Tile::kK; k += 32U) {
            if (k >= live_k) break;
            // ldmatrix x4 of 8-bit codes: matrix j of lane l is row (j & 1) * 8 + l % 8, bytes (j >> 1) * 16 for
            // A, and column (j >> 1) * 8 + l % 8, bytes (j & 1) * 16 for an N-tile pair of B: the m16n8k32 layout.
            std::uint32_t a[Tile::kMTiles][4], b[Tile::kNTiles][2];
#pragma unroll
            for (unsigned mt = 0U; mt < Tile::kMTiles; ++mt)
                ptx::ldsm_x4(a[mt], &stage[wm + mt * kTileM + (lane & 15U)][k + (lane >> 4U) * 16U]);
#pragma unroll
            for (unsigned p = 0U; p < Tile::kNTiles / 2U; ++p) {
                unsigned r[4];
                ptx::ldsm_x4(r, &stage[BM + wn + p * 2U * kTileN + ((lane >> 4U) << 3U) + (lane & 7U)]
                                      [k + ((lane >> 3U) & 1U) * 16U]);
                b[2U * p][0] = r[0];
                b[2U * p][1] = r[1];
                b[2U * p + 1U][0] = r[2];
                b[2U * p + 1U][1] = r[3];
            }
#pragma unroll
            for (unsigned mt = 0U; mt < Tile::kMTiles; ++mt) {
#pragma unroll
                for (unsigned nt = 0U; nt < Tile::kNTiles; ++nt) {
                    if constexpr (fp8) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
                        mma_fp8<false, false, true>(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
#else
                        mma_fp8(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
#endif
                    } else {
                        ptx::mma_s8_accumulate(a[mt], b[nt][0], b[nt][1], acc[mt][nt]);
                    }
                }
            }
        }
    }
    ptx::cp_async_wait<0>();

    const auto* a_scales = static_cast<const float*>(args.a.scales);
    const auto* b_scales = static_cast<const float*>(args.b.scales);
    const unsigned group = lane / 4U, quad = lane % 4U;
    struct HalfTile {
        float values[BM];
        unsigned indices[BM];
        unsigned nonfinite[BM];
    };
    // The two warp columns contribute to the same output rows. Only the
    // first column needs shared storage to pass its warp picks to the second.
    HalfTile* half_tile = nullptr;
    if constexpr (Pick) {
        static_assert(Format == lp::Format::int8 && !Batch);
        static_assert(sizeof(ring) + sizeof(HalfTile) <= 48U * 1024U);
        __shared__ HalfTile scratch;
        half_tile = &scratch;
    }
    namespace ha = ::strix::head_argmax;
    ha::Pick second[Tile::kMTiles][2];
#pragma unroll
    for (unsigned mt = 0U; mt < Tile::kMTiles; ++mt) {
#pragma unroll
        for (unsigned half = 0U; half < 2U; ++half) {
            const auto m = m0 + wm + mt * kTileM + group + 8U * half;
            unsigned active = 0U;
            if constexpr (Pick) active = __ballot_sync(0xffffffffU, m < args.m);
            if (m >= args.m) continue;
            const float a_scale = a_scales[m];
            ha::Pick pick{};
            float* row = nullptr;
            if constexpr (!Pick)
                row = reinterpret_cast<float*>(static_cast<std::uint8_t*>(args.output.data) +
                                               m * args.output.row_stride_bytes);
#pragma unroll
            for (unsigned nt = 0U; nt < Tile::kNTiles; ++nt) {
                const auto n = n0 + wn + nt * kTileN + 2U * quad;
                if (n >= args.n) continue;
                float value[2];
#pragma unroll
                for (unsigned e = 0U; e < 2U; ++e) {
                    const auto dot = acc[mt][nt][2U * half + e];
                    const float raw = [&] {
                        if constexpr (fp8) return dot;
                        else return __int2float_rn(dot);
                    }();
                    // Same scale product, FMA rounding and boundary as the 32 x 32 staged tile.
                    const float scale = __fmul_rn(a_scale, n + e < args.n ? b_scales[n + e] : 0.0F);
                    value[e] = finish_row_weight(__fmaf_rn(raw, scale, 0.0F),
                        Pick ? lp::RowWeightEpilogue::bf16_softcap : epilogue, softcap);
                }
                if constexpr (Pick) {
#pragma unroll
                    for (unsigned e = 0U; e < 2U; ++e) {
                        if (n + e >= args.n) continue;
                        if (!isfinite(value[e])) ++pick.nonfinite;
                        else if (ha::better(value[e], static_cast<unsigned>(n + e), pick.value, pick.index)) {
                            pick.value = value[e];
                            pick.index = static_cast<unsigned>(n + e);
                        }
                    }
                } else {
                    if (n + 1U < args.n && reinterpret_cast<std::uintptr_t>(row + n) % alignof(float2) == 0U)
                        *reinterpret_cast<float2*>(row + n) = make_float2(value[0], value[1]);
                    else {
                        row[n] = value[0];
                        if (n + 1U < args.n) row[n + 1U] = value[1];
                    }
                }
            }
            if constexpr (Pick) {
                // One four-lane group owns the eight columns of one MMA row.
                // Both shuffle steps stay within the group, including tail CTAs.
                for (unsigned delta = 2U; delta != 0U; delta >>= 1U) {
                    const ha::Pick other{__shfl_xor_sync(active, pick.value, delta, 4),
                                         __shfl_xor_sync(active, pick.index, delta, 4),
                                         __shfl_xor_sync(active, pick.nonfinite, delta, 4)};
                    pick = ha::merge(pick, other);
                }
                if (quad == 0U && wn == 0U) {
                    const auto r = m - m0;
                    half_tile->values[r] = pick.value;
                    half_tile->indices[r] = pick.index;
                    half_tile->nonfinite[r] = pick.nonfinite;
                }
                second[mt][half] = pick;
            }
        }
    }
    if constexpr (Pick) {
        __syncthreads();
        if (quad == 0U && wn != 0U) {
            const auto chunks = 1U + (args.n - 1U) / Tile::kCols;
            auto* partial = static_cast<ha::Pick*>(args.output.data);
#pragma unroll
            for (unsigned mt = 0U; mt < Tile::kMTiles; ++mt) {
#pragma unroll
                for (unsigned half = 0U; half < 2U; ++half) {
                    const unsigned r = wm + mt * kTileM + group + 8U * half;
                    const auto m = m0 + r;
                    if (m >= args.m) continue;
                    const ha::Pick first{half_tile->values[r], half_tile->indices[r], half_tile->nonfinite[r]};
                    partial[m * chunks + n0 / Tile::kCols] = ha::merge(first, second[mt][half]);
                }
            }
        }
    }
#else
    (void)work;
    (void)m_tiles;
    (void)epilogue;
    (void)softcap;
    __trap();
#endif
}

} // namespace detail

struct RowWeightBandLaunch {
    using Kernel = void (*)(lp::GemmQArgs, unsigned, lp::RowWeightEpilogue, float);
    std::array<Kernel, 3> kernels{};  // BM 32, 64, 128
    std::array<Kernel, 3> pick_kernels{};  // fixed INT8, BF16 softcap then tile pick
    lp::Operand weights{};
    unsigned units{};
    bool pdl{};

    [[nodiscard]] explicit operator bool() const noexcept { return kernels[0] != nullptr; }
};

// Bind outside stream capture. The sm_120 image is required: the e4m3 chain uses the kind::f8f6f4 instruction of
// the staged tile, and an older JIT image would not compute the same bits.
inline cudaError_t prepare_row_weight_band(lp::Operand weights, unsigned width, unsigned units, bool request_pdl,
                                           RowWeightBandLaunch& output) {
    output = {};
    if (width == 0U || width % 32U != 0U) return cudaErrorInvalidValue;
    using enum lp::Format;
    RowWeightBandLaunch launch{};
    if (weights == lp::int8_row_weight) {
        if (width > lp::kTensorInt8DotMaxK) return cudaErrorInvalidValue;
        launch.kernels = {detail::row_weight_band<int8, 32U>, detail::row_weight_band<int8, 64U>,
                          detail::row_weight_band<int8, 128U>};
        launch.pick_kernels = {detail::row_weight_band<int8, 32U, false, true>,
                               detail::row_weight_band<int8, 64U, false, true>,
                               detail::row_weight_band<int8, 128U, false, true>};
    } else if (weights == lp::e4m3_row_weight) {
        launch.kernels = {detail::row_weight_band<fp8_e4m3, 32U>, detail::row_weight_band<fp8_e4m3, 64U>,
                          detail::row_weight_band<fp8_e4m3, 128U>};
    } else {
        return cudaErrorNotSupported;
    }
    bool pdl = request_pdl;
    for (const auto kernel : launch.kernels) {
        cudaFuncAttributes image{};
        if (const auto status = cudaFuncGetAttributes(&image, kernel); status != cudaSuccess) return status;
        if (image.binaryVersion < 120 || image.ptxVersion < 120) return cudaErrorNotSupported;
        pdl = pdl && image.ptxVersion >= 90;
    }
    launch.weights = weights;
    launch.units = units;
    launch.pdl = pdl;
    output = launch;
    return cudaSuccess;
}

// The band reads tight rows: codes at stride K (16-byte aligned base, K % 32 == 0), contiguous FP32 row scales and
// an FP32 output with a 4-byte aligned pitch. False leaves the call to the caller's incumbent body.
inline bool bind_row_weight_band_args(const RowWeightBandLaunch& launch, lp::GemmQArgs& args) {
    if (!launch || args.m == 0U || args.n == 0U || args.k == 0U || args.k % 32U != 0U) return false;
    if (launch.weights == lp::int8_row_weight && args.k > lp::kTensorInt8DotMaxK) return false;
    const auto tight = [width = args.k](lp::OperandView& view) {
        if (view.row_stride_bytes == 0U) view.row_stride_bytes = width;
        if (view.column_stride_bytes == 0U) view.column_stride_bytes = 1U;
        if (view.scale_row_stride_bytes == 0U) view.scale_row_stride_bytes = sizeof(float);
        return view.data && view.scales && view.row_stride_bytes == width && view.column_stride_bytes == 1U &&
            view.scale_row_stride_bytes == sizeof(float) &&
            reinterpret_cast<std::uintptr_t>(view.data) % 16U == 0U &&
            reinterpret_cast<std::uintptr_t>(view.scales) % alignof(float) == 0U;
    };
    if (!tight(args.a) || !tight(args.b) || !args.output.data) return false;
    if (args.output.row_stride_bytes == 0U) args.output.row_stride_bytes = args.n * sizeof(float);
    return args.output.row_stride_bytes >= args.n * sizeof(float) &&
        args.output.row_stride_bytes % alignof(float) == 0U &&
        reinterpret_cast<std::uintptr_t>(args.output.data) % alignof(float) == 0U;
}

[[nodiscard]] inline std::string_view row_weight_band_identity(const RowWeightBandLaunch& launch) noexcept {
    return launch ? lp::kTensorW8A8BandIdentity : std::string_view{};
}

inline cudaError_t enqueue_row_weight_band(const RowWeightBandLaunch& launch, lp::GemmQArgs args, cudaStream_t stream,
                                           lp::RowWeightEpilogue epilogue, float softcap) {
    if (!launch) return cudaErrorNotSupported;
    if (!bind_row_weight_band_args(launch, args)) return cudaErrorInvalidValue;
    const bool pick = epilogue == lp::RowWeightEpilogue::pick;
    if (pick && (!launch.pick_kernels[0] || args.n >= ::strix::head_argmax::kNone))
        return cudaErrorNotSupported;
    if (pick || epilogue == lp::RowWeightEpilogue::bf16_softcap) {
        if (!(softcap > 0.0F) || !std::isfinite(softcap)) return cudaErrorInvalidValue;
    } else if (epilogue != lp::RowWeightEpilogue::raw && epilogue != lp::RowWeightEpilogue::bf16) {
        return cudaErrorInvalidValue;
    }
    const unsigned rows = lp::tensor_w8a8_band_rows(args.m, args.n, launch.units);
    const auto m_tiles = (args.m + rows - 1U) / rows;
    const auto n_tiles = (args.n + lp::kTensorW8A8BandCols - 1U) / lp::kTensorW8A8BandCols;
    constexpr std::size_t max_grid = 0x7fffffffU;
    if (m_tiles > max_grid / n_tiles) return cudaErrorInvalidValue;
    const auto& kernels = pick ? launch.pick_kernels : launch.kernels;
    const auto kernel = kernels[rows == 32U ? 0U : rows == 64U ? 1U : 2U];
    return cuda_core::launch_pdl_smem_if(launch.pdl, kernel, dim3(static_cast<unsigned>(m_tiles * n_tiles)),
        dim3(detail::RowBandTile<32U>::kThreads), 0U, stream, args, static_cast<unsigned>(m_tiles), epilogue, softcap);
}

// All members in a launch keep the original band height and their own N and K extents.
inline cudaError_t enqueue_fp8_row_band_batch(const detail::RowBandBatch& batch, unsigned blocks, unsigned band_rows,
                                              bool pdl, cudaStream_t stream) {
    using enum lp::Format;
    const auto kernel = band_rows == 32U ? detail::row_weight_band<fp8_e4m3, 32U, true> :
        band_rows == 64U ? detail::row_weight_band<fp8_e4m3, 64U, true> :
                          detail::row_weight_band<fp8_e4m3, 128U, true>;
    return cuda_core::launch_pdl_smem_if(pdl, kernel, dim3(blocks), dim3(detail::RowBandTile<32U>::kThreads),
        0U, stream, batch, 0U, lp::RowWeightEpilogue::raw, 0.0F);
}

} // namespace strix::cuda::core::lowprec
