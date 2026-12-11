// Shared MoE core: the exact grouped routed-expert kernels (pair count, scan, fill, grouped projection, activation,
// merge). Textual fragment included inside the launcher's namespace; the including file provides ExactAddr,
// kExactOut / kExactPairs / kExactWaves, WeightKind and the load / store helpers. Model launchers only bind and launch.
template <template <class> class Addr>
__global__ void exact_grouped_count_kernel(Addr<const std::uint32_t> routes, Addr<const float> weights,
    std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts, std::uint32_t* counts, std::uint32_t* status) {
    const auto p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows * top_k) return;
    const auto r = p / top_k, s = p % top_k;
    const auto e = *routes.at(r, s);
    if (e >= experts || !isfinite(*weights.at(r, s))) { atomicOr(status, 1U); return; }
    atomicAdd(&counts[e], 1U);
}
// offsets[e] = sum of counts below e; cursor = copy of offsets for the fill. One wave32 (the launch is dim3(1) x
// dim3(32)): lane l owns the contiguous experts of moe_core::exact_grouped_scan_range; its local sum, an exclusive
// wave scan of the lane sums, then the lane's own prefix walk. Integer sums, so the offsets equal the serial walk's
// whatever the grouping. cursor may alias counts (window rows): every lane reads its counts in the first pass, the
// scan's shuffles order all those reads before any store, and the second pass reads each count before its own store.
#if !defined(STRIX_MOE_EXACT_GROUPED_SCAN_ELSEWHERE)  // an includer built as several TUs defines this kernel in one of them
__global__ void exact_grouped_scan_kernel(const std::uint32_t* counts, std::uint32_t experts, std::uint32_t* offsets,
    std::uint32_t* cursor) {
    if (blockIdx.x != 0U || threadIdx.x >= 32U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    const auto [first, last] = moe_core::exact_grouped_scan_range(experts, lane);
    std::uint32_t local = 0;
    for (auto e = first; e < last; ++e) local += counts[e];
    std::uint32_t inclusive = local;
#pragma unroll
    for (unsigned d = 1U; d < 32U; d *= 2U) {
        const auto up = static_cast<std::uint32_t>(__shfl_up(static_cast<int>(inclusive), d, 32));
        if (lane >= d) inclusive += up;
    }
    std::uint32_t sum = inclusive - local;
    for (auto e = first; e < last; ++e) { const auto n = counts[e]; offsets[e] = sum; cursor[e] = sum; sum += n; }
    if (lane == 31U) offsets[experts] = inclusive;
}
#endif
template <template <class> class Addr>
__global__ void exact_grouped_fill_kernel(Addr<const std::uint32_t> routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t* cursor, std::uint32_t* pairs, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows * top_k) return;
    const auto e = *routes.at(p / top_k, p % top_k);
    pairs[atomicAdd(&cursor[e], 1U)] = p;
}

// Input of pair p = (r, s): in.at(r, s) (routed rows: slot stride 0; intermediates: the pair's [gate | up] slot).
// Output: out.at(r, s) + out_offset + output index.
// Staged trait (moe_core::exact_grouped_strip_lds_bytes != 0, dynamic LDS = that many bytes): the block decodes its
// kExactOut x width strip once into LDS (FP32, [feature][output]) with the same load_weight<Kind> values, and every
// wave / pair tile reads it there instead of re-decoding it per tile. Operands and accumulation order are unchanged.
// Paired launch (separate gate and up of one kind and width): output strips [0, split) read `weights` (rows
// expert * split + o), strips [split, outputs) read `weights_hi` (rows expert * (outputs - split) + o - split); a single
// tensor passes split == outputs. The block only picks its tensor; every dot is the one of its own launch.
// Waves (moe_core::exact_grouped_block_waves): pair tiles of one expert per block sharing the strip; only which wave
// evaluates which tile changes.
template <typename Input, WeightKind Kind, bool Staged, std::uint32_t Waves>
__global__ __launch_bounds__(32U * Waves) void exact_batched_expert_projection_kernel(
    ExactAddr<const Input> input, std::uint32_t top_k,
    const void* weights_lo, const void* weights_hi, std::uint32_t split, std::uint32_t width, std::uint32_t outputs,
    const std::uint32_t* offsets, const std::uint32_t* pairs,
    ExactAddr<float> out, std::uint32_t out_offset, const std::uint32_t* status) {
    static_assert(kExactOut == 4U, "the staged strip holds one float4 per feature");
    extern __shared__ float4 exact_strip[];
    if (*status != 0U) return;
    const auto expert = static_cast<std::uint32_t>(blockIdx.y);
    const auto o0 = static_cast<std::uint32_t>(blockIdx.x) * kExactOut;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    const bool hi = o0 >= split;
    const void* const weights = hi ? weights_hi : weights_lo;
    const auto row0 = static_cast<std::uint64_t>(expert) * (hi ? outputs - split : split) + (hi ? o0 - split : o0);
    if constexpr (Staged) {
        if (begin == end) return;   // block-uniform: no thread reaches the barrier
        for (auto f = static_cast<std::uint32_t>(threadIdx.x); f < width; f += 32U * Waves)
            exact_strip[f] = make_float4(load_weight<Kind>(weights, width, row0, f),
                load_weight<Kind>(weights, width, row0 + 1U, f), load_weight<Kind>(weights, width, row0 + 2U, f),
                load_weight<Kind>(weights, width, row0 + 3U, f));
        __syncthreads();
    }
    for (auto tile = begin + wave * kExactPairs; tile < end; tile += Waves * kExactPairs) {
        std::uint32_t pair[kExactPairs];
        const Input* in[kExactPairs];
#pragma unroll
        for (std::uint32_t q = 0; q < kExactPairs; ++q) {
            pair[q] = pairs[tile + q < end ? tile + q : tile];
            in[q] = input.at(pair[q] / top_k, pair[q] % top_k);
        }
        float acc[kExactOut][kExactPairs][8];
#pragma unroll
        for (std::uint32_t o = 0; o < kExactOut; ++o)
#pragma unroll
            for (std::uint32_t q = 0; q < kExactPairs; ++q)
#pragma unroll
                for (std::uint32_t j = 0; j < 8U; ++j) acc[o][q][j] = 0.0F;
        for (std::uint32_t i = 0; i < width; i += kThreads) {
#pragma unroll
            for (std::uint32_t j = 0; j < 8U; ++j) {
                const auto feature = i + 32U * j + lane;
                if (feature >= width) continue;
                float w[kExactOut];
                if constexpr (Staged) {
                    const float4 s = exact_strip[feature];
                    w[0] = s.x; w[1] = s.y; w[2] = s.z; w[3] = s.w;
                } else {
#pragma unroll
                    for (std::uint32_t o = 0; o < kExactOut; ++o) w[o] = load_weight<Kind>(weights, width, row0 + o, feature);
                }
#pragma unroll
                for (std::uint32_t q = 0; q < kExactPairs; ++q) {
                    const float a = load_expert_activation<Kind>(in[q], feature);
#pragma unroll
                    for (std::uint32_t o = 0; o < kExactOut; ++o) acc[o][q][j] += a * w[o];
                }
            }
        }
#pragma unroll
        for (std::uint32_t q = 0; q < kExactPairs; ++q)
#pragma unroll
            for (std::uint32_t o = 0; o < kExactOut; ++o) {
                float* v = acc[o][q];
                v[0] += v[4]; v[1] += v[5]; v[2] += v[6]; v[3] += v[7];
                v[0] += v[2]; v[1] += v[3];
                v[0] += v[1];
                float s = v[0];
                for (int st = 16; st > 0; st /= 2) s += __shfl_down(s, static_cast<unsigned>(st), 32);
                if (lane == 0U && tile + q < end) out.at(pair[q] / top_k, pair[q] % top_k)[out_offset + o0 + o] = s;
            }
    }
}

// Tile trait (contract and layout: moe_core::exact_tile_* in strix/moe/exact_grouped_workspace.hpp). The same
// dot as exact_batched_expert_projection_kernel, evaluated depth-first by one thread per (pair, output): leaf u of a slab
// is the FMA chain acc + a * w from +0 over its M contiguous positions (features t + 256 m, m ascending), the slab's 8
// leaves reduce as recursive halves (tree strides 128 / 64 / 32), and the 32 slab values merge through a binary counter
// (strides 16 .. 1), left operand first as in the wave form. A block owns 64 pairs x 64 outputs of one expert; each
// thread 4 pairs x 4 outputs. The activation and the dequantised weight slab (load_weight<Kind>, the serial values)
// stage through LDS, so each operand load feeds 4 FMAs in registers and each staged value 64 (instead of 4).
// v[4 i + k] is pair 4 ty + i, output 4 tx + k.
template <std::uint32_t Terms, std::uint32_t Leaves>
__device__ __forceinline__ void exact_tile_subtree(const float* as, const float* ws, std::uint32_t leaf,
    std::uint32_t ta, std::uint32_t tw, float (&v)[16]) {
    if constexpr (Leaves == 1U) {
#pragma unroll
        for (std::uint32_t x = 0; x < 16U; ++x) v[x] = 0.0F;
#pragma unroll
        for (std::uint32_t m = 0; m < Terms; ++m) {
            const auto s = leaf * Terms + m;
            const float4 a4 = *reinterpret_cast<const float4*>(as + s * moe_core::exact_tile_pairs + ta);
            const float4 w4 = *reinterpret_cast<const float4*>(ws + s * moe_core::exact_tile_outputs + tw);
            const float a[4] = {a4.x, a4.y, a4.z, a4.w}, w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (std::uint32_t i = 0; i < 4U; ++i)
#pragma unroll
                for (std::uint32_t k = 0; k < 4U; ++k) v[4U * i + k] += a[i] * w[k];
        }
    } else {
        float right[16];
        exact_tile_subtree<Terms, Leaves / 2U>(as, ws, leaf, ta, tw, v);
        exact_tile_subtree<Terms, Leaves / 2U>(as, ws, leaf + Leaves / 2U, ta, tw, right);
#pragma unroll
        for (std::uint32_t x = 0; x < 16U; ++x) v[x] = v[x] + right[x];
    }
}

// Binary-counter merge of slab b's value into the pending partials (level L of Levels = log2(slabs); tree stride
// (slabs / 2) >> L): bit L of b set ->
// carry = pending[L] + carry (left sibling first) and go up; clear -> park carry at level L. Compile-time levels keep
// pending in registers.
template <std::uint32_t L, std::uint32_t Levels>
__device__ __forceinline__ void exact_tile_merge(std::uint32_t b, float (&pending)[Levels][16], float (&carry)[16]) {
    if (((b >> L) & 1U) == 0U) {
#pragma unroll
        for (std::uint32_t x = 0; x < 16U; ++x) pending[L][x] = carry[x];
        return;
    }
#pragma unroll
    for (std::uint32_t x = 0; x < 16U; ++x) carry[x] = pending[L][x] + carry[x];
    if constexpr (L + 1U < Levels) exact_tile_merge<L + 1U, Levels>(b, pending, carry);
}

// input: rows in tile order (moe_core::exact_tile_position of width); out_group != 0 stores output o at
// (o / out_group) * out_group + exact_tile_position(o % out_group, out_group) (the gate/up slots in the down's order).
// SlabLeaves: depth-first leaves per staged slab (moe_core::exact_tile_slab_leaves: 64 / M wide, 8 narrow).
template <typename Input, WeightKind Kind, std::uint32_t Terms, std::uint32_t SlabLeaves>
__global__ __launch_bounds__(moe_core::exact_tile_threads) void exact_tiled_expert_projection_kernel(
    ExactAddr<const Input> input, std::uint32_t top_k, const void* weights, std::uint32_t outputs,
    const std::uint32_t* offsets, const std::uint32_t* pairs, ExactAddr<float> out, std::uint32_t out_offset,
    std::uint32_t out_group, const std::uint32_t* status) {
    namespace mc = moe_core;
    static_assert(mc::exact_tile_threads == 256U && mc::exact_tile_pairs == 64U && mc::exact_tile_outputs == 64U,
        "the body below is written for this tile");
    static_assert(SlabLeaves == mc::exact_tile_slab_leaves(Terms, true) || SlabLeaves == mc::exact_tile_slab_leaves(Terms, false),
        "a slab plan of moe_core::exact_tile_slab_leaves");
    static_assert(Kind != WeightKind::h32_iq4_nl, "lane-transformed activations stay on the wave form");
    extern __shared__ float4 exact_tile_lds[];
    if (*status != 0U) return;
    const auto expert = static_cast<std::uint32_t>(blockIdx.y);
    const auto o0 = static_cast<std::uint32_t>(blockIdx.x) * mc::exact_tile_outputs;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    if (begin == end) return;   // block-uniform: no thread reaches a barrier
    static_assert(Terms >= 1U && Terms <= mc::exact_tile_max_terms);
    constexpr std::uint32_t width = Terms * mc::exact_tile_leaves, terms = Terms;
    constexpr std::uint32_t slab_leaves = SlabLeaves, slabs = mc::exact_tile_leaves / slab_leaves;
    constexpr std::uint32_t levels = mc::exact_tile_log2(slabs);          // outer counter levels
    constexpr std::uint32_t slab = slab_leaves * terms;                   // positions per slab
    constexpr bool narrow = slab_leaves == mc::exact_tile_narrow_slab_leaves;
    static_assert(slab % 4U == 0U && (1U << levels) == slabs);
    auto* as = reinterpret_cast<float*>(exact_tile_lds);      // [slab position][64 pairs]
    auto* ws = as + slab * mc::exact_tile_pairs;              // [slab position][64 outputs]
    const auto tid = static_cast<std::uint32_t>(threadIdx.x);
    const auto ta = 4U * (tid / 16U), tw = 4U * (tid % 16U);
    // Staging: activation row / weight row sp, quarter q. Activations: positions [q slab / 4, (q + 1) slab / 4).
    // Weights: superblock column m = q, q + 4 (< M), all slab leaves (one K-block per unit: shared scale loads); the
    // wide plan with M < 4 splits the slab's leaves of column q % M over the q / M-th part instead (every quarter
    // decodes slab / 4 weights; the narrow M = 2 plan leaves quarters 2, 3 without weights).
    const auto sp = tid % 64U, quarter = tid / 64U;
    const auto wrow = static_cast<std::uint64_t>(expert) * outputs + o0 + sp;
    for (auto tile = begin; tile < end; tile += mc::exact_tile_pairs) {
        const auto sp_pair = pairs[tile + sp < end ? tile + sp : tile];
        const Input* arow = input.at(sp_pair / top_k, sp_pair % top_k);
        float pending[levels][16], carry[16];
#pragma unroll
        for (std::uint32_t l = 0; l < levels; ++l)
#pragma unroll
            for (std::uint32_t x = 0; x < 16U; ++x) pending[l][x] = 0.0F;
        for (std::uint32_t b = 0; b < slabs; ++b) {
            __syncthreads();   // the previous slab's reads are done
            const auto base = b * slab;
#pragma unroll
            for (std::uint32_t i = 0; i < slab / 4U; ++i) {
                const auto s = quarter * (slab / 4U) + i;
                as[s * mc::exact_tile_pairs + sp] = load_activation(arow + base + s);
            }
            // Leaf u of slab b is tree leaf t = bitrev8(slab_leaves b + u) = bitrev8(u) + bitrev8(slab_leaves b) (disjoint
            // bits; narrow: bitrev3(u) * 32 + bitrev5(b)).
            // The mask is a no-op (bitrev8(S b) < 256 / S); it tells the compiler which bits the slab index owns, so the
            // K-block of a compile-time leaf is known and its scale loads are shared across the slab's leaves.
            const auto residue_low = narrow ? mc::exact_tile_bitrev8(b) >> 3U : mc::exact_tile_bitrev8(slab_leaves * b) & (slabs - 1U);
            if constexpr (terms >= 4U || narrow) {
                for (auto m = quarter; m < terms; m += 4U) {
#pragma unroll
                    for (std::uint32_t u = 0; u < slab_leaves; ++u) {
                        const auto t = mc::exact_tile_bitrev8(u) + residue_low;
                        ws[(u * terms + m) * mc::exact_tile_outputs + sp] =
                            load_weight<Kind>(weights, width, wrow, t + mc::exact_tile_leaves * m);
                    }
                }
            } else {
                // Column and first leaf of the quarter as compile-time values (quarter is wave-uniform: waves 2 q,
                // 2 q + 1), so every leaf's position in its K-block folds to a constant.
                constexpr std::uint32_t part = slab_leaves * terms / 4U;   // leaves of column m per quarter
                const auto stage = [&](auto quarter_constant) {
                    constexpr std::uint32_t q = decltype(quarter_constant)::value, m = q % terms, u0 = q / terms * part;
#pragma unroll
                    for (std::uint32_t i = 0; i < part; ++i) {
                        const auto u = u0 + i;
                        const auto t = mc::exact_tile_bitrev8(u) + residue_low;
                        ws[(u * terms + m) * mc::exact_tile_outputs + sp] =
                            load_weight<Kind>(weights, width, wrow, t + mc::exact_tile_leaves * m);
                    }
                };
                if (quarter == 0U) stage(std::integral_constant<std::uint32_t, 0U>{});
                else if (quarter == 1U) stage(std::integral_constant<std::uint32_t, 1U>{});
                else if (quarter == 2U) stage(std::integral_constant<std::uint32_t, 2U>{});
                else stage(std::integral_constant<std::uint32_t, 3U>{});
            }
            __syncthreads();
            exact_tile_subtree<Terms, slab_leaves>(as, ws, 0U, ta, tw, carry);
            exact_tile_merge<0U, levels>(b, pending, carry);
        }
        // After the last slab (all counter bits set) carry holds the 16 whole dots.
#pragma unroll
        for (std::uint32_t i = 0; i < 4U; ++i) {
            if (tile + ta + i >= end) break;
            const auto pair = pairs[tile + ta + i];
            float* row = out.at(pair / top_k, pair % top_k) + out_offset;
#pragma unroll
            for (std::uint32_t k = 0; k < 4U; ++k) {
                const auto o = o0 + tw + k;
                const auto at = out_group ? o / out_group * out_group + mc::exact_tile_position(o % out_group, out_group) : o;
                row[at] = carry[4U * i + k];
            }
        }
    }
}

// Rows of the routed input in tile order (moe_core::exact_tile_position): a copy, no arithmetic.
template <typename Storage>
__global__ void exact_tile_permute_rows_kernel(ExactAddr<const Storage> input, Storage* tiled, std::uint32_t width,
    const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto f = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto r = static_cast<std::uint32_t>(blockIdx.y);
    if (f >= width) return;
    tiled[static_cast<std::uint64_t>(r) * width + moe_core::exact_tile_position(f, width)] = input.at(r, 0U)[f];
}

template <typename Storage>
__global__ void exact_grouped_merge_kernel(ExactAddr<const float> dots, ExactAddr<const float> route_weights,
    ExactAddr<Storage> outputs, std::uint32_t top_k, std::uint32_t hidden, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= hidden) return;
    float acc = 0.0F;
    for (std::uint32_t s = 0; s < top_k; ++s)
        acc = acc + dots.at(r, s)[o] * *route_weights.at(r, s);
    store_activation(&outputs.at(r, 0U)[o], acc);
}
