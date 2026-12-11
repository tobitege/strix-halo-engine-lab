// Prefill HC projections of fast-prefill-f16wmma-v1 (prefill-only arithmetic, not the split-K /
// lane-chain contract): v_wmma_f32_16x16x16_f16 with FP32 accumulation over the whole K range.
//
// Operands: the effective Q8_0 weights scale * code (exact in FP32) rounded to FP16 (RNE) by a pack
// kernel per call; the normalized rows rounded to FP16 (RNE) when staged; the low values rounded to
// FP16 for the up projection. The FP32 low values, the injection (an FP32 FMA chain over k ascending
// on the FP32 inputs and weights) and the stream mix (stream order, as the lane-chain kernels) keep
// the FP32 arithmetic of the other forms. Only the two GEMMs change their operand precision and
// reduction order. The BF16 code form keeps each signed code exact and scales
// the K32 FP32 sum. Two BF16 activation planes carry the normalized values and
// the post-SiLU low values into their respective contractions.
//
// WMMA layouts (wave32): A lane l (and l + 16) = row l % 16, 16 halves of K; B lane l = column l % 16;
// D element e of lane l = (row 2 e + l / 16, column l % 16).
namespace hcw_operand = ::strix::core::q8_wmma;
using Q8OperandForm = hcw_operand::OperandForm;

typedef _Float16 hcw_v16h __attribute__((ext_vector_type(16)));
typedef float hcw_v8f __attribute__((ext_vector_type(8)));

// Geometry-independent tile shapes. Projection: blocks of 256 rows x 64 low outputs, 8 waves of 32 rows x 64 outputs
// (2 x 4 tiles). Output: blocks of 256 rows x 16 features (x 4 streams), 8 waves of 32 rows.
constexpr unsigned kHcwProjCols = 64U, kHcwProjRows = 256U;
constexpr unsigned kHcwPitch = HcwGeometry::stage_pitch;  // halves per staged LDS row of 32 K values (80 bytes)
constexpr unsigned kHcwOutRows = 256U, kHcwOutFeatures = 16U;
constexpr std::uint32_t kHcwLowRows = known_prefill_max_rows;
// Layout of one compiled WMMA geometry G (HcPromptGeometries): the kernels of this route take G as a template trait
// and derive every extent from it. Low outputs: rank, projection column blocks of 64 (the first `streams` blocks
// also form the injection), K16 steps of the up GEMM, FP16 pack sizes.
template <class G>
struct HcwShape {
    static constexpr unsigned hidden = G::hidden, streams = G::streams, rank = G::rank, width = G::width,
                              stages = G::stages, stream_stages = G::stream_stages, rank_blocks = G::rank_blocks;
    static constexpr unsigned proj_col_blocks = rank / kHcwProjCols, k16 = rank / 16U;
    // Up-weight tile of one output block in LDS (halves): K16 steps x 4 streams x 16 features x 16 K values.
    static constexpr unsigned out_tile = k16 * 4U * kHcwOutFeatures * 16U;
    static constexpr std::uint64_t down_pack_halves = G::down_pack_halves, up_pack_halves = G::up_pack_halves;
    // Bytes of one Q8_0 up-weight row (rank codes).
    static constexpr std::uint64_t up_row_bytes = std::uint64_t{rank_blocks} * 34U;
    static_assert(streams == 4U, "the WMMA kernels mix four streams (four accumulators, / 4 epilogue)");
    static_assert(rank % kHcwProjCols == 0U, "the projection covers the rank with whole 64-output column blocks");
    static_assert(proj_col_blocks >= streams, "the first `streams` column blocks also form the injection");
    static_assert(G::stage_pitch == kHcwPitch, "staged K32 rows share one LDS pitch");
    static_assert(stages % 2U == 0U, "the depth-2 projection consumes stages in pairs");
    static_assert(hidden % 128U == 0U, "the out16 CTA covers 128 features, the WMMA output 16");
    static_assert(out_tile % (8U * 256U) == 0U && out_tile * 2U <= 65536U, "the up tile loads as whole uint4 rounds and fits LDS");
};
// Scratch extents: the maximum over the compiled geometries (the fast-path geometry is the largest).
struct HcwScratchExtents {
    std::uint64_t down = 0, up = 0, rank = 0;
};
template <class... Gs>
constexpr HcwScratchExtents hcw_scratch_extents(::strix::core::hc::GeometryList<Gs...>) {
    HcwScratchExtents e;
    ((e.down = Gs::down_pack_halves > e.down ? Gs::down_pack_halves : e.down,
      e.up = Gs::up_pack_halves > e.up ? Gs::up_pack_halves : e.up, e.rank = Gs::rank > e.rank ? Gs::rank : e.rank), ...);
    return e;
}
constexpr std::uint64_t kHcwDownPackHalves = hcw_scratch_extents(HcPromptGeometries{}).down;
constexpr std::uint64_t kHcwUpPackHalves = hcw_scratch_extents(HcPromptGeometries{}).up;
constexpr std::uint32_t kHcwMaxRank = static_cast<std::uint32_t>(hcw_scratch_extents(HcPromptGeometries{}).rank);
static_assert(kHcwDownPackHalves == HcwGeometry::down_pack_halves && kHcwUpPackHalves == HcwGeometry::up_pack_halves &&
                  kHcwMaxRank == HcwGeometry::rank, "the fast-path geometry sizes the scratch (its layout is unchanged)");
// Fast-path geometry extents used by the forms compiled for it only (FP16 normalized rows, lane-chain / output v3 /
// packed-coefficient outputs, recompute tile projection, inverse reuse).
constexpr unsigned kHcwRank = HcwGeometry::rank, kHcwWidth = HcwGeometry::width, kHcwStages = HcwGeometry::stages;
// Row pitch (halves) of the FP16 normalized rows: 128 bytes of padding keep the rows of one load instruction off
// one memory channel (an unpadded 20480-byte pitch made the projection 2.5x slower).
constexpr std::uint32_t kHcwNorm16Pitch = kHcwWidth + 64U;  // padded feature pitch

__device__ __forceinline__ hcw_v8f hcw_wmma(const hcw_v16h& a, const hcw_v16h& b, const hcw_v8f& c) {
    return STRIX_HIP_WMMA_F16(a, b, c);
}
__device__ __forceinline__ float hcw_q8_scale(const unsigned char* block) {
    const auto bits = static_cast<unsigned short>(block[0] | (block[1] << 8U));
    return __half2float(__ushort_as_half(bits));
}
__device__ __forceinline__ float hcw_q8_value(const unsigned char* block, unsigned k) {
    return hcw_q8_scale(block) * static_cast<float>(static_cast<signed char>(block[2U + k]));
}
template <Q8OperandForm Form>
__device__ __forceinline__ _Float16 hcw_pack_operand(const unsigned char* block, unsigned k, bool& bad) {
    if constexpr (Form == Q8OperandForm::F16Product) {
        const float value = hcw_q8_value(block, k);
        bad |= !(__builtin_fabsf(value) <= 65504.0F);
        return static_cast<_Float16>(value);
    } else {
        return hcw_operand::weight<Form>(0.0F, static_cast<signed char>(block[2U + k]));
    }
}

// Down weights (Q8_0 [rank][width], 320 x 10240 on the fast-path geometry) -> FP16 [column block rank / 64][stage
// width / 32][output 64][32 K values]. One thread per (output, Q8 block). Sets *overflow when an effective weight is
// not finite in FP16.
template <class G = HcwGeometry, Q8OperandForm Form = Q8OperandForm::F16Product>
__global__ __launch_bounds__(256) void hcw_pack_down_kernel(const unsigned char* __restrict__ down, _Float16* __restrict__ out,
    unsigned* __restrict__ overflow) {
    using H = HcwShape<G>;
    const unsigned index = blockIdx.x * 256U + threadIdx.x;
    if (index >= H::rank * H::stages) return;
    const unsigned o = index / H::stages, j = index % H::stages;
    const auto* block = down + (static_cast<std::uint64_t>(o) * H::stages + j) * 34U;
    auto* dst = out + ((static_cast<std::uint64_t>(o / kHcwProjCols) * H::stages + j) * kHcwProjCols + o % kHcwProjCols) * 32U;
    bool bad = false;
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) {
        _Float16 h[8];
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) h[k] = hcw_pack_operand<Form>(block, 8U * q + k, bad);
        uint4 word;
        __builtin_memcpy(&word, h, 16U);
        reinterpret_cast<uint4*>(dst)[q] = word;
    }
    if (bad) atomicOr(overflow, 1U);
}

// Up weights (Q8_0 [4 * hidden][rank], row s * hidden + f; [4 * 2560][320] on the fast-path geometry) -> FP16
// [feature block hidden / 16][k16 rank / 16][stream 4][feature 16][16 K values].
// A 32-byte code row uses two of the eight 16-byte bank groups. Exchange the
// chunks in every other group of four feature rows to spread the vector reads.
__device__ __forceinline__ unsigned hcw_code_chunk_xor(unsigned feature) { return (feature / 4U) & 1U; }

template <class G = HcwGeometry, Q8OperandForm Form = Q8OperandForm::F16Product>
__global__ __launch_bounds__(256) void hcw_pack_up_kernel(const unsigned char* __restrict__ up, _Float16* __restrict__ out,
    unsigned hidden, unsigned* __restrict__ overflow) {
    using H = HcwShape<G>;
    const unsigned index = blockIdx.x * 256U + threadIdx.x;
    if (index >= 4U * hidden * H::rank_blocks) return;
    const unsigned n = index / H::rank_blocks, j = index % H::rank_blocks, s = n / hidden, f = n % hidden;
    const auto* block = up + static_cast<std::uint64_t>(index) * 34U;
    bool bad = false;
#pragma unroll
    for (unsigned h = 0; h < 2U; ++h) {
        const unsigned k16 = 2U * j + h;
        auto* dst = out + (((static_cast<std::uint64_t>(f / kHcwOutFeatures) * H::k16 + k16) * 4U + s) * kHcwOutFeatures +
            f % kHcwOutFeatures) * 16U;
#pragma unroll
        for (unsigned q = 0; q < 2U; ++q) {
            _Float16 v[8];
#pragma unroll
            for (unsigned k = 0; k < 8U; ++k) v[k] = hcw_pack_operand<Form>(block, 16U * h + 8U * q + k, bad);
            uint4 word;
            __builtin_memcpy(&word, v, 16U);
            const unsigned slot = Form == Q8OperandForm::Bf16CodeScaleK32 ? q ^ hcw_code_chunk_xor(f) : q;
            reinterpret_cast<uint4*>(dst)[slot] = word;
        }
    }
    if (bad) atomicOr(overflow, 1U);
}

__device__ __forceinline__ hcw_v16h hcw_lds_fragment(const _Float16* p, unsigned chunk_xor = 0U) {
    hcw_v16h v;
    const uint4 lo = reinterpret_cast<const uint4*>(p)[chunk_xor], hi = reinterpret_cast<const uint4*>(p)[chunk_xor ^ 1U];
    __builtin_memcpy(&v, &lo, 16U);
    __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16U);
    return v;
}

// FP16-input form of hcw_projection_kernel (see there).
template <class G>
__device__ __forceinline__ void hcw_projection_half(const HyperWideRows& rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16) {
    using H = HcwShape<G>;
    __shared__ __align__(16) _Float16 bs[2][kHcwProjCols * kHcwPitch];
    __shared__ __align__(16) _Float16 as[8][32U * kHcwPitch];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, cb = blockIdx.x, sub = lane % 4U, rq = lane / 4U;
    const unsigned row0 = blockIdx.y * kHcwProjRows + wave * 32U;
    const std::uint64_t pitch = rows.normalized16_pitch;
    const _Float16* x = rows.normalized16 + static_cast<std::uint64_t>(min(row0 + rq, rows.count - 1U)) * pitch + 8U * sub;
    unsigned valid = 0U;
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) valid |= (row0 + 8U * q + rq < rows.count ? 1U : 0U) << q;
    const bool injecting = inject && cb < streams;
    const float* w = injecting ? inject + static_cast<std::uint64_t>(cb) * H::width + 8U * sub : nullptr;
    const auto* bsrc = reinterpret_cast<const uint4*>(pack + static_cast<std::uint64_t>(cb) * H::stages * kHcwProjCols * 32U) + threadIdx.x;
    const unsigned bdst = (threadIdx.x / 4U) * kHcwPitch + (threadIdx.x % 4U) * 8U;
    uint4 xa[4];
    uint4 bw;
    const auto load = [&](unsigned stage) {
        bw = bsrc[stage * (kHcwProjCols * 32U / 8U)];
#pragma unroll
        for (unsigned q = 0; q < 4U; ++q)
            xa[q] = valid >> q & 1U ? *reinterpret_cast<const uint4*>(x + stage * 32U + 8U * q * pitch)
                                    : make_uint4(0U, 0U, 0U, 0U);
    };
    hcw_v8f acc[2][4];
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c) acc[t][c] = hcw_v8f{};
    float injection[4];
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) injection[q] = 0.0F;
    load(0U);
    for (unsigned stage = 0; stage < H::stages; ++stage) {
        const unsigned buffer = stage & 1U;
        *reinterpret_cast<uint4*>(&bs[buffer][bdst]) = bw;
#pragma unroll
        for (unsigned q = 0; q < 4U; ++q) *reinterpret_cast<uint4*>(as[wave] + (8U * q + rq) * kHcwPitch + 8U * sub) = xa[q];
        if (injecting) {
            const float4 c0 = *reinterpret_cast<const float4*>(w + stage * 32U), c1 = *reinterpret_cast<const float4*>(w + stage * 32U + 4U);
            const float c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                _Float16 h[8];
                __builtin_memcpy(h, &xa[q], 16U);
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) injection[q] = fmaf(static_cast<float>(h[j]), c[j], injection[q]);
            }
        }
        __syncthreads();
        if (stage + 1U < H::stages) load(stage + 1U);
#pragma unroll
        for (unsigned h = 0; h < 2U; ++h) {
            const hcw_v16h a0 = hcw_lds_fragment(as[wave] + (lane % 16U) * kHcwPitch + 16U * h);
            const hcw_v16h a1 = hcw_lds_fragment(as[wave] + (16U + lane % 16U) * kHcwPitch + 16U * h);
#pragma unroll
            for (unsigned c = 0; c < 4U; ++c) {
                const hcw_v16h b = hcw_lds_fragment(&bs[buffer][(16U * c + lane % 16U) * kHcwPitch + 16U * h]);
                acc[0][c] = hcw_wmma(a0, b, acc[0][c]);
                acc[1][c] = hcw_wmma(a1, b, acc[1][c]);
            }
        }
    }
    const float divisor = static_cast<float>(streams);
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = row0 + 16U * t + 2U * e + lane / 16U, col = cb * kHcwProjCols + 16U * c + lane % 16U;
                if (r >= rows.count) continue;
                const float scaled = acc[t][c][e] / divisor, low = scaled * sigmoid(scaled);
                wide_row(rows.normalized, rows.normalized_stride, r)[H::width + col] = low;
                low16[static_cast<std::uint64_t>(r) * H::rank + col] = static_cast<_Float16>(low);
                if (rows.low_t) rows.low_t[static_cast<std::uint64_t>(col) * rows.low_t_pitch + r] = low;
            }
    if (!injecting) return;
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) {
        float v = injection[q];
        v = v + wide2_partner<1U>(v);
        v = v + wide2_partner<2U>(v);
        if (sub == 0U && (valid >> q & 1U))
            wide_row(rows.injection, rows.injection_stride, row0 + 8U * q + rq)[cb] = 2.0F * sigmoid(v / divisor);
    }
}

// Fast-profile HC norm: rows_prepare_hyper_norm_kernel's values (same expression), plus their FP16 (RNE) copy for
// the FP16-input projection at normalized16[(8 tile + row) * kHcwNorm16Pitch + feature]. Prefill tiles only.
// WriteF32 = false (STRIX_HCW_NORM16=2): only the FP16 copy is written; the projection and the lane-chain output read it.
template <typename Storage, bool WriteF32 = true>
__global__ void rows_prepare_hyper_norm16_kernel(HyperTileRows rows, const void* norm, std::uint32_t norm_type,
    std::uint32_t hidden, float epsilon, _Float16* __restrict__ normalized16) {
    const auto stream = blockIdx.x;
    const auto* input = static_cast<const Storage*>(tiled(rows.input[blockIdx.y], rows.tile_input, rows));
    auto* normalized = tiled(rows.normalized[blockIdx.y], rows.tile_normalized, rows);
    auto* half = normalized16 + (static_cast<std::uint64_t>(blockIdx.z) * kWindowRows + blockIdx.y) * kHcwNorm16Pitch;
    const auto lane = threadIdx.x;
    const auto base = static_cast<std::uint64_t>(stream) * hidden;
    __shared__ float reduction[kThreads];
    __shared__ float inverse;
    float sum = 0.0F;
    for (std::uint32_t feature = lane; feature < hidden; feature += kThreads) {
        const float value = load_activation(input, base + feature);
        sum += value * value;
    }
    reduction[lane] = sum;
    __syncthreads();
    for (std::uint32_t stride = kThreads / 2U; stride > 0; stride >>= 1U) {
        if (lane < stride) reduction[lane] += reduction[lane + stride];
        __syncthreads();
    }
    if (lane == 0) inverse = rsqrtf(reduction[0] / static_cast<float>(hidden) + epsilon);
    __syncthreads();
    for (std::uint32_t feature = lane; feature < hidden; feature += kThreads) {
        const float value = load_activation(input, base + feature) * inverse * load_norm_weight(norm, norm_type, stream * hidden + feature);
        if constexpr (WriteF32) normalized[base + feature] = value;
        half[base + feature] = static_cast<_Float16>(value);
    }
}

// STRIX_HCW_NORMFREE norm: rows_prepare_hyper_norm_kernel's inverse (same leaves, tree and rsqrt) of stream blockIdx.x of
// tile row (8 blockIdx.z + blockIdx.y), stored at inverses[4 row + stream]; the normalized values are not written.
template <typename Storage>
__global__ void rows_prepare_hyper_inverse_kernel(HyperTileRows rows, std::uint32_t hidden, float epsilon, float* __restrict__ inverses) {
    const auto stream = blockIdx.x;
    const auto* input = static_cast<const Storage*>(tiled(rows.input[blockIdx.y], rows.tile_input, rows));
    const auto lane = threadIdx.x;
    const auto base = static_cast<std::uint64_t>(stream) * hidden;
    __shared__ float reduction[kThreads];
    float sum = 0.0F;
    for (std::uint32_t feature = lane; feature < hidden; feature += kThreads) {
        const float value = load_activation(input, base + feature);
        sum += value * value;
    }
    reduction[lane] = sum;
    __syncthreads();
    for (std::uint32_t stride = kThreads / 2U; stride > 0; stride >>= 1U) {
        if (lane < stride) reduction[lane] += reduction[lane + stride];
        __syncthreads();
    }
    if (lane == 0)
        inverses[4ULL * (static_cast<std::uint64_t>(blockIdx.z) * kWindowRows + blockIdx.y) + stream] =
            rsqrtf(reduction[0] / static_cast<float>(hidden) + epsilon);
}

// Low projection (+ injection): block (column block cb, 256-row block); wave w owns rows 32 w .. + 31.
// Per stage (32 K values) load q = 0..7 of lane l reads row 4 q + l / 8, K values 4 (l % 8) .. + 3 (four
// rows x 128 bytes per instruction), stores them as FP16 into the wave's LDS rows and, in column blocks
// cb < streams, adds them into injection output cb's FP32 partial of that row (4 FMAs, k ascending).
// The 8 partials of a row (lanes of one 8-lane group) are summed by a xor tree at the end.
// The 64 x 32 FP16 weights of a stage are shared by the 8 waves through LDS (double-buffered).
// Half: the rows come as the FP16 copy the fast-profile HC norm writes (rows.normalized16, the same RNE values
// this kernel would round to, so the WMMA operands and low values are unchanged): load q = 0..3 of lane l reads
// row 8 q + l / 4, K values 8 (l % 4) .. + 7 (eight rows x 64 bytes per instruction, half the bytes), and the
// injection chains run on those FP16 values widened to FP32 (4 partials per row, xor tree over 4 lanes).
// Recompute (STRIX_HCW_NORMFREE): the rows are recomputed from the BF16 input streams as the norm computes them,
// (input * inverse) * weight in FP32, when staged (load q reads the same row's 4 BF16 values, 8 bytes); the FP16
// operands and the injection chains see the same FP32 values.
template <bool Half, bool Recompute, class G, Q8OperandForm Form>
__device__ __forceinline__ void hcw_projection(const HyperWideRows& rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16,
    const unsigned char* __restrict__ raw) {
    using H = HcwShape<G>;
    constexpr bool scaled = Form == Q8OperandForm::Bf16CodeScaleK32;
    static_assert(!scaled || (!Half && !Recompute));
    if constexpr (Half) { hcw_projection_half<G>(rows, pack, inject, streams, low16); return; } else {
    __shared__ __align__(16) _Float16 bs[2][kHcwProjCols * kHcwPitch];
    __shared__ __align__(16) _Float16 as[8][32U * kHcwPitch];
    __shared__ __align__(16) _Float16 residual[scaled ? 8U * 32U * kHcwPitch : 1U];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, cb = blockIdx.x, sub = lane % 8U, rq = lane / 8U;
    const unsigned row0 = blockIdx.y * kHcwProjRows + wave * 32U;
    const float* x = Recompute ? nullptr : wide_row(rows.normalized, rows.normalized_stride, min(row0 + rq, rows.count - 1U)) + 4U * sub;
    const auto* xr = Recompute ? static_cast<const unsigned char*>(wide_row(rows.input, rows.input_stride, min(row0 + rq, rows.count - 1U))) +
        8U * sub : nullptr;
    const std::uint64_t step = 4U * (Recompute ? rows.input_stride : rows.normalized_stride);
    unsigned valid = 0U;
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) valid |= (row0 + 4U * q + rq < rows.count ? 1U : 0U) << q;
    const bool injecting = inject && cb < streams;
    const float* w = injecting ? inject + static_cast<std::uint64_t>(cb) * H::width + 4U * sub : nullptr;
    const auto* bsrc = reinterpret_cast<const uint4*>(pack + static_cast<std::uint64_t>(cb) * H::stages * kHcwProjCols * 32U) + threadIdx.x;
    const unsigned bdst = (threadIdx.x / 4U) * kHcwPitch + (threadIdx.x % 4U) * 8U;
    float4 xa[8];
    uint2 xraw[8];
    float inverse[8];
    uint4 bw;
    const auto load = [&](unsigned stage) {
        bw = bsrc[stage * (kHcwProjCols * 32U / 8U)];
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            if constexpr (Recompute)
                xraw[q] = valid >> q & 1U ? *reinterpret_cast<const uint2*>(xr + stage * 64U + q * step) : make_uint2(0U, 0U);
            else
                xa[q] = valid >> q & 1U ? *reinterpret_cast<const float4*>(reinterpret_cast<const unsigned char*>(x + stage * 32U) + q * step)
                                        : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    };
    hcw_v8f acc[2][4];
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c) acc[t][c] = hcw_v8f{};
    float injection[8];
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) injection[q] = 0.0F;
    load(0U);
    for (unsigned stage = 0; stage < H::stages; ++stage) {
        const unsigned buffer = stage & 1U;
        *reinterpret_cast<uint4*>(&bs[buffer][bdst]) = bw;
        if constexpr (Recompute) {
            constexpr unsigned kStreamStages = H::stages / 4U;
            if (stage % kStreamStages == 0U)
#pragma unroll
                for (unsigned q = 0; q < 8U; ++q)
                    inverse[q] = rows.inverse[4ULL * min(row0 + 4U * q + rq, rows.count - 1U) + stage / kStreamStages];
            const float4 nw = *reinterpret_cast<const float4*>(rows.norm_weight + stage * 32U + 4U * sub);
#pragma unroll
            for (unsigned q = 0; q < 8U; ++q) {
                // The FP32 product is materialized (opaque to the compiler) before the FP16 conversion: otherwise the
                // multiply folds into v_fma_mix*_f16, which rounds the exact product to FP16 once (measured: tokens differ).
                const auto f32 = [](float v) { asm("" : "+v"(v)); return v; };
                const float a = inverse[q];
                xa[q] = make_float4(f32(__uint_as_float(xraw[q].x << 16U) * a * nw.x), f32(__uint_as_float(xraw[q].x & 0xffff0000U) * a * nw.y),
                    f32(__uint_as_float(xraw[q].y << 16U) * a * nw.z), f32(__uint_as_float(xraw[q].y & 0xffff0000U) * a * nw.w));
            }
        }
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            const float x4[] = {xa[q].x, xa[q].y, xa[q].z, xa[q].w};
            _Float16 h[4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) h[j] = hcw_operand::operand<Form>(x4[j]);
            const unsigned slot = (4U * q + rq) * kHcwPitch + 4U * sub;
            uint2 word;
            __builtin_memcpy(&word, h, 8U);
            *reinterpret_cast<uint2*>(as[wave] + slot) = word;
            if constexpr (scaled) {
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) h[j] = hcw_operand::residual(x4[j], h[j]);
                __builtin_memcpy(&word, h, 8U);
                *reinterpret_cast<uint2*>(residual + wave * 32U * kHcwPitch + slot) = word;
            }
        }
        if (injecting) {
            const float4 c = *reinterpret_cast<const float4*>(w + stage * 32U);
#pragma unroll
            for (unsigned q = 0; q < 8U; ++q) {
                injection[q] = fmaf(xa[q].x, c.x, injection[q]);
                injection[q] = fmaf(xa[q].y, c.y, injection[q]);
                injection[q] = fmaf(xa[q].z, c.z, injection[q]);
                injection[q] = fmaf(xa[q].w, c.w, injection[q]);
            }
        }
        __syncthreads();
        if constexpr (!scaled) if (stage + 1U < H::stages) load(stage + 1U);
        if constexpr (scaled) {
            // One K32 block contains two K16 fragments and two BF16 activation planes.
#pragma unroll
            for (unsigned c = 0; c < 4U; ++c) {
                const auto col = 16U * c + lane % 16U;
                const auto* wblock = raw + (std::uint64_t{cb * kHcwProjCols + col} * H::stages + stage) * 34U;
                const float scale = hcw_q8_scale(wblock);
                const auto* b = bs[buffer] + col * kHcwPitch;
                const auto b0 = hcw_lds_fragment(b), b1 = hcw_lds_fragment(b + 16U);
#pragma unroll
                for (unsigned t = 0; t < 2U; ++t) {
                    const unsigned offset = (16U * t + lane % 16U) * kHcwPitch;
                    const auto* a = as[wave] + offset;
                    const auto* r = residual + wave * 32U * kHcwPitch + offset;
                    auto high = hcw_operand::dot<Form>(hcw_lds_fragment(a), b0, {});
                    high = hcw_operand::dot<Form>(hcw_lds_fragment(a + 16U), b1, high);
                    auto lo = hcw_operand::dot<Form>(hcw_lds_fragment(r), b0, {});
                    lo = hcw_operand::dot<Form>(hcw_lds_fragment(r + 16U), b1, lo);
                    acc[t][c] = hcw_operand::scale_k32(scale, high + lo, acc[t][c]);
                }
            }
        } else
#pragma unroll
        for (unsigned h = 0; h < 2U; ++h) {
            const hcw_v16h a0 = hcw_lds_fragment(as[wave] + (lane % 16U) * kHcwPitch + 16U * h);
            const hcw_v16h a1 = hcw_lds_fragment(as[wave] + (16U + lane % 16U) * kHcwPitch + 16U * h);
#pragma unroll
            for (unsigned c = 0; c < 4U; ++c) {
                const hcw_v16h b = hcw_lds_fragment(&bs[buffer][(16U * c + lane % 16U) * kHcwPitch + 16U * h]);
                acc[0][c] = hcw_wmma(a0, b, acc[0][c]);
                acc[1][c] = hcw_wmma(a1, b, acc[1][c]);
            }
        }
        if constexpr (scaled) if (stage + 1U < H::stages) load(stage + 1U);
    }
    const float divisor = static_cast<float>(streams);
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = row0 + 16U * t + 2U * e + lane / 16U, col = cb * kHcwProjCols + 16U * c + lane % 16U;
                if (r >= rows.count) continue;
                const float projected = acc[t][c][e] / divisor, low = projected * sigmoid(projected);
                wide_row(rows.normalized, rows.normalized_stride, r)[H::width + col] = low;
                low16[static_cast<std::uint64_t>(r) * H::rank + col] = static_cast<_Float16>(low);
                // Transposed FP32 copy for the lane-chain output kernel (wide2_hyper_output_kernel).
                if (rows.low_t) rows.low_t[static_cast<std::uint64_t>(col) * rows.low_t_pitch + r] = low;
            }
    if (!injecting) return;
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) {
        float v = injection[q];
        v = v + wide2_partner<1U>(v);
        v = v + wide2_partner<2U>(v);
        v = v + wide2_partner<4U>(v);
        if (sub == 0U && (valid >> q & 1U))
            wide_row(rows.injection, rows.injection_stride, row0 + 4U * q + rq)[cb] = 2.0F * sigmoid(v / divisor);
    }
    }
}

template <bool Half, bool Recompute = false, class G = HcwGeometry>
__global__ __launch_bounds__(256) void hcw_projection_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16) {
    hcw_projection<Half, Recompute, G, Q8OperandForm::F16Product>(rows, pack, inject, streams, low16, nullptr);
}

template <class G>
__global__ __launch_bounds__(256) void hcw_projection_q8_bf16_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16, const unsigned char* __restrict__ raw) {
    hcw_projection<false, false, G, Q8OperandForm::Bf16CodeScaleK32>(rows, pack, inject, streams, low16, raw);
}

// Up projection + stream mix: block (256-row block, feature block of 16); the block's FP16 weights
// (16 features x 4 streams x 320) sit in LDS; wave w computes rows 32 w .. + 31 (2 row tiles) x the 4
// streams' tiles, reading its FP16 low fragments from global, then mixes the streams in the lane
// (gate -> sigmoid -> normalized * gate in stream order, / streams) as the lane-chain kernels. The
// epilogue's normalized values are loaded before the GEMM so their DRAM latency overlaps it.
template <typename Storage, class G, Q8OperandForm Form>
__device__ __forceinline__ void hcw_output(const HyperWideRows& rows, const _Float16* __restrict__ pack,
    const _Float16* __restrict__ low16, std::uint32_t hidden, const unsigned char* __restrict__ raw) {
    using H = HcwShape<G>;
    constexpr bool scaled = Form == Q8OperandForm::Bf16CodeScaleK32;
    constexpr unsigned Tile = H::out_tile;
    __shared__ __align__(16) _Float16 bt[Tile];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, fb = blockIdx.y;
    const auto* src = reinterpret_cast<const uint4*>(pack + static_cast<std::uint64_t>(fb) * Tile);
#pragma unroll
    for (unsigned m = 0; m < Tile / 8U / 256U; ++m)
        reinterpret_cast<uint4*>(bt)[threadIdx.x + 256U * m] = src[threadIdx.x + 256U * m];
    const unsigned row0 = blockIdx.x * kHcwOutRows + wave * 32U;
    const unsigned ar0 = row0 + lane % 16U, ar1 = ar0 + 16U;
    const bool v0 = ar0 < rows.count, v1 = ar1 < rows.count;
    const auto* l0 = scaled ? nullptr : reinterpret_cast<const uint4*>(low16 + static_cast<std::uint64_t>(v0 ? ar0 : 0U) * H::rank);
    const auto* l1 = scaled ? nullptr : reinterpret_cast<const uint4*>(low16 + static_cast<std::uint64_t>(v1 ? ar1 : 0U) * H::rank);
    const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
    uint4 p0{}, p1{}, q0{}, q1{};
    if constexpr (!scaled) {
        p0 = v0 ? l0[0] : zero; p1 = v0 ? l0[1] : zero;
        q0 = v1 ? l1[0] : zero; q1 = v1 ? l1[1] : zero;
    }
    hcw_v8f acc[2][4];
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned s = 0; s < 4U; ++s) acc[t][s] = hcw_v8f{};
    const unsigned feature = fb * kHcwOutFeatures + lane % 16U;
    float nv[2][8][4];
    if constexpr (!scaled) {
#pragma unroll
        for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = row0 + 16U * t + 2U * e + lane / 16U;
                const auto* normalized = wide_row(rows.normalized, rows.normalized_stride, r < rows.count ? r : 0U);
#pragma unroll
                for (unsigned s = 0; s < 4U; ++s) nv[t][e][s] = normalized[static_cast<std::uint64_t>(s) * hidden + feature];
            }
    }
    __syncthreads();
    if constexpr (scaled) {
        for (unsigned j = 0; j < H::rank_blocks; ++j) {
#pragma unroll
            for (unsigned t = 0; t < 2U; ++t) {
                const auto r = t ? ar1 : ar0;
                const auto* low = wide_row(rows.normalized, rows.normalized_stride, r < rows.count ? r : 0U) +
                    H::width + j * 32U;
                hcw_v16h a0, a1, r0, r1;
#pragma unroll
                for (unsigned k = 0; k < 16U; ++k) {
                    const float x0 = r < rows.count ? low[k] : 0.0F;
                    const float x1 = r < rows.count ? low[k + 16U] : 0.0F;
                    const auto high0 = hcw_operand::operand<Form>(x0), high1 = hcw_operand::operand<Form>(x1);
                    a0[k] = high0; r0[k] = hcw_operand::residual(x0, high0);
                    a1[k] = high1; r1[k] = hcw_operand::residual(x1, high1);
                }
#pragma unroll
                for (unsigned s = 0; s < 4U; ++s) {
                    const auto c = s * hidden + feature;
                    const float scale = hcw_q8_scale(raw + (std::uint64_t{c} * H::rank_blocks + j) * 34U);
                    const auto* b = bt + ((2U * j * 4U + s) * kHcwOutFeatures + lane % 16U) * 16U;
                    const unsigned chunk_xor = hcw_code_chunk_xor(feature);
                    const auto b0 = hcw_lds_fragment(b, chunk_xor);
                    const auto b1 = hcw_lds_fragment(b + 4U * kHcwOutFeatures * 16U, chunk_xor);
                    auto high = hcw_operand::dot<Form>(a0, b0, {});
                    high = hcw_operand::dot<Form>(a1, b1, high);
                    auto lo = hcw_operand::dot<Form>(r0, b0, {});
                    lo = hcw_operand::dot<Form>(r1, b1, lo);
                    acc[t][s] = hcw_operand::scale_k32(scale, high + lo, acc[t][s]);
                }
            }
        }
    } else {
        const auto fragment = [](uint4 lo, uint4 hi) {
            hcw_v16h v;
            __builtin_memcpy(&v, &lo, 16U);
            __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16U);
            return v;
        };
        for (unsigned k = 0; k < H::k16; ++k) {
            const hcw_v16h a0 = fragment(p0, p1), a1 = fragment(q0, q1);
            if (k + 1U < H::k16) {
                p0 = v0 ? l0[2U * k + 2U] : zero; p1 = v0 ? l0[2U * k + 3U] : zero;
                q0 = v1 ? l1[2U * k + 2U] : zero; q1 = v1 ? l1[2U * k + 3U] : zero;
            }
#pragma unroll
            for (unsigned s = 0; s < 4U; ++s) {
                const hcw_v16h b = hcw_lds_fragment(bt + ((k * 4U + s) * kHcwOutFeatures + lane % 16U) * 16U);
                acc[0][s] = hcw_wmma(a0, b, acc[0][s]);
                acc[1][s] = hcw_wmma(a1, b, acc[1][s]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r = row0 + 16U * t + 2U * e + lane / 16U;
            if (r >= rows.count) continue;
            float mixed = 0.0F;
#pragma unroll
            for (unsigned s = 0; s < 4U; ++s) {
                const float val = scaled ?
                    wide_row(rows.normalized, rows.normalized_stride, r)[static_cast<std::uint64_t>(s) * hidden + feature] : nv[t][e][s];
                mixed += val * sigmoid(acc[t][s][e]);
            }
            store_activation(&wide_row(static_cast<Storage*>(rows.output), rows.output_stride, r)[feature], mixed / 4.0F);
        }
}

template <typename Storage, class G = HcwGeometry>
__global__ __launch_bounds__(256) void hcw_output_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    const _Float16* __restrict__ low16, std::uint32_t hidden) {
    hcw_output<Storage, G, Q8OperandForm::F16Product>(rows, pack, low16, hidden, nullptr);
}

template <typename Storage, class G>
__global__ __launch_bounds__(256) void hcw_output_q8_bf16_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    std::uint32_t hidden, const unsigned char* __restrict__ raw) {
    hcw_output<Storage, G, Q8OperandForm::Bf16CodeScaleK32>(rows, pack, nullptr, hidden, raw);
}

#include "core/lowprec_hip/hc_prefill_down.inc"

HipPrefillPoolOwner& hc_prefill_pool_owner(){static HipPrefillPoolOwner owner;return owner;}

// Stream inverses of the STRIX_HCW_NORMFREE norm (kHcwLowRows x 4 floats).
float* hcw_inverse_scratch(std::uint32_t rows = 8192U, bool setup = false) {
    static HipPrefillPool pool;
    return static_cast<float*>(pool.get(std::uint64_t{hc_prefill_pool_owner().rows(rows)} * 4U * sizeof(float),
        "HC WMMA rows: inverse scratch",setup));
}

// FP16 copy of the normalized rows (kHcwLowRows x kHcwNorm16Pitch halves), written by the fast-profile HC norm.
_Float16* hcw_normalized16_scratch(std::uint32_t rows = 8192U, bool setup = false) {
    static HipPrefillPool pool;
    return static_cast<_Float16*>(pool.get(std::uint64_t{hc_prefill_pool_owner().rows(rows)} * kHcwNorm16Pitch * 2U,
        "HC WMMA rows: FP16 normalized-row scratch",setup));
}

struct HcwScratch {
    _Float16* down = nullptr;
    _Float16* up = nullptr;
    _Float16* low16 = nullptr;
    unsigned* overflow = nullptr;
};
HcwScratch hcw_scratch(std::uint32_t rows = 8192U, bool setup = false) {
    static HipPrefillPool pool;
    const auto capacity = hc_prefill_pool_owner().rows(rows);
    const std::uint64_t bytes = (kHcwDownPackHalves + kHcwUpPackHalves + std::uint64_t{capacity} * kHcwMaxRank) * 2U + 256U;
    auto* base = static_cast<_Float16*>(pool.get(bytes, "HC WMMA rows: scratch", setup));
    HcwScratch s;
    s.down = base; s.up = base + kHcwDownPackHalves; s.low16 = s.up + kHcwUpPackHalves;
    s.overflow = reinterpret_cast<unsigned*>(s.low16 + std::uint64_t{capacity} * kHcwMaxRank);
    if (setup && hipMemset(s.overflow, 0, 256U) != hipSuccess)
        throw std::runtime_error("HC WMMA rows: scratch initialization failed");
    return s;
}

// Q8_0 injection weights [streams][width] (one row per stream) expanded to the FP32 weights the WMMA projections read:
// scale * code, exact in FP32 (the effective Q8_0 value). One thread per Q8_0 block of 32 values.
__global__ __launch_bounds__(256) void hcw_unpack_injection_kernel(const unsigned char* __restrict__ inject,
    float* __restrict__ out, std::uint32_t blocks) {
    const unsigned index = blockIdx.x * 256U + threadIdx.x;
    if (index >= blocks) return;
    const auto* block = inject + static_cast<std::uint64_t>(index) * 34U;
    auto* dst = reinterpret_cast<float4*>(out + static_cast<std::uint64_t>(index) * 32U);
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q)
        dst[q] = make_float4(hcw_q8_value(block, 4U * q), hcw_q8_value(block, 4U * q + 1U), hcw_q8_value(block, 4U * q + 2U),
            hcw_q8_value(block, 4U * q + 3U));
}
template <class... Gs>
constexpr std::uint64_t hcw_injection_floats(::strix::core::hc::GeometryList<Gs...>) {
    std::uint64_t m = 0;
    ((m = std::uint64_t{Gs::streams} * Gs::width > m ? std::uint64_t{Gs::streams} * Gs::width : m), ...);
    return m;
}
// FP32 copy of a Q8_0 injection (streams x width floats of the largest WMMA geometry). Launches on one stream are
// ordered, so a site's copy is consumed by its projection before the next site rewrites it.
float* hcw_injection_scratch(bool setup = false) {
    static HipPrefillPool pool;
    return static_cast<float*>(pool.get(hcw_injection_floats(HcPromptGeometries{}) * sizeof(float),
        "HC WMMA rows: FP32 injection scratch", setup));
}
// The FP32 injection weights of a WMMA call: the tensor itself (FP32), or its per-call FP32 expansion (Q8_0) into
// `into` (an owner's buffer of hcw_injection_floats floats) or, when null, the prefill injection scratch.
const void* hcw_injection_f32(const void* inject, std::uint32_t type, std::uint64_t streams, std::uint64_t width,
    hipStream_t stream, float* into = nullptr) {
    if (!inject || type == 0U) return inject;
    if (type != 8U || width % 32U || streams * width > hcw_injection_floats(HcPromptGeometries{}))
        throw std::invalid_argument("HC WMMA rows: injection weights must be FP32 or Q8_0 of a compiled geometry");
    const auto blocks = static_cast<std::uint32_t>(streams * width / 32U);
    auto* out = into ? into : hcw_injection_scratch();
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, hcw_unpack_injection_kernel, dim3((blocks + 255U) / 256U), dim3(256U), 0, stream,
        static_cast<const unsigned char*>(inject), out, blocks);
    check_hip(hipGetLastError(), "HC WMMA rows: injection expansion launch");
    return out;
}
