// Routed operand of the combine: the stored routed BF16 row (Merge = void), or the routed MoE top-k merge formed in
// this prologue from the route slots (Merge = Qpf2kMergeForm<Dot, H32>, strix/moe_routed_merge.hpp): the standalone
// merge's FP32 fmaf chain per element (k ascending), its BF16 rule and its zeroing / status rules. The merged words
// then take the combine's add and rounding, so the fused row is the bits of merge -> combine -> inject -> norm, with
// no routed [T, hidden] row written or read.
template <class Dot, bool H32> struct Qpf2kMergeForm {
    using dot = Dot;
    static constexpr bool zeroing = strix::moe_merge::zeroing_form(H32, std::is_same_v<Dot, std::uint16_t>);
};
// Eight merged routed BF16 values (four words) of one row at features f .. f + 7 (f = 256 c + 8 t). Returns true when
// a zeroing form stored zeros for a non-finite pair.
template <class Merge, unsigned H>
__device__ __forceinline__ bool qpf2k_routed_merge_packet(const Qpf2kRoutedMergeRows& m, std::uint32_t row, unsigned f,
    unsigned error, std::uint32_t (&words)[4]) {
    using Dot = typename Merge::dot;
    if constexpr (Merge::zeroing) {
        if (error) {
#pragma unroll
            for (unsigned w = 0; w < 4U; ++w) words[w] = 0U;
            return false;
        }
    }
    const auto* weights = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(m.weights) +
        static_cast<std::uint64_t>(row) * m.weight_stride);
    const Dot* raw = static_cast<const Dot*>(m.rawdots) + static_cast<std::uint64_t>(row) * m.top_k * H + f;
    float sum[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) sum[j] = 0.0F;
    for (std::uint32_t k = 0; k < m.top_k; ++k) {
        const float weight = weights[k];
        const Dot* slot = raw + static_cast<std::uint64_t>(k) * H;
        float v[8];
        if constexpr (std::is_same_v<Dot, std::uint16_t>) {
            const uint4 x = *reinterpret_cast<const uint4*>(slot);
            const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (unsigned w = 0; w < 4U; ++w) { v[2U * w] = qpf2k_bf16(xw[w], 0U); v[2U * w + 1U] = qpf2k_bf16(xw[w], 1U); }
        } else {
            const float4 x = reinterpret_cast<const float4*>(slot)[0], y = reinterpret_cast<const float4*>(slot)[1];
            v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; v[4] = y.x; v[5] = y.y; v[6] = y.z; v[7] = y.w;
        }
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) sum[j] = fmaf(weight, v[j], sum[j]);
    }
    bool nonfinite = false;
#pragma unroll
    for (unsigned w = 0; w < 4U; ++w) {
        const float lo = sum[2U * w], hi = sum[2U * w + 1U];
        if constexpr (Merge::zeroing) {
            if (!isfinite(lo) || !isfinite(hi)) { words[w] = 0U; nonfinite = true; continue; }
        }
        words[w] = strix::moe_merge::merge_bf16_bits(__float_as_uint(lo)) |
            (strix::moe_merge::merge_bf16_bits(__float_as_uint(hi)) << 16U);
    }
    return nonfinite;
}

// Kernel operand of the fused merge: the route rows plus the form as a type (Form = Qpf2kMergeForm<Dot, H32>).
template <class Form> struct Qpf2kRoutedMerge {
    using form = Form;
    Qpf2kRoutedMergeRows rows;
};
template <class T> __device__ __forceinline__ const T& qpf2k_routed_operand(const T& routed) { return routed; }

// Routed... is empty (the incumbent forms: the stored routed row when Combine) or one Qpf2kRoutedMerge<Form> (PF-2
// fused prologue: routed top-k merge + shared add + HC inject + inverse RMS + the form's epilogues in one launch). The
// body stays in the kernel itself so the incumbent instantiations keep their machine code.
template <bool Combine, bool Recompute, class Geometry, bool DownI8 = false, bool NextInject = false,
    bool SharedCombine = false, class... Routed>
__global__ __launch_bounds__(32U * Geometry::streams) void qpf2k_inject_norm_kernel(Qpf2kInjectNormRows a, Routed... merge) {
    constexpr unsigned H = Geometry::hidden, C = H / 256U;
    constexpr bool Merged = sizeof...(Routed) != 0U;
    static_assert(sizeof...(Routed) <= 1U);
    static_assert(H % 256U == 0U && Geometry::streams == kInjectNormStreams);
    static_assert(!NextInject || (DownI8 && !Recompute));
    static_assert(!SharedCombine || (Combine && Recompute));
    static_assert(!Merged || (Combine && !SharedCombine));
    // Shared tile: SharedCombine (wave 0 forms the row) or Merged (wave s forms chunks c = s, s + streams, ...).
    constexpr bool Tiled = SharedCombine || Merged;
    __shared__ __align__(16) uint4 combined_tile[Tiled ? H / 8U : 1U];
    __shared__ __align__(16) float normalized_tile[NextInject ? Geometry::streams * H : 1U];
    const unsigned row = blockIdx.x, s = threadIdx.x / 32U, t = threadIdx.x % 32U;
    const auto* hyper = qpf2k_row(a.hyper, a.hyper_stride, row) + s * H + 8U * t;
    const auto* hidden = qpf2k_row(a.hidden, a.hidden_stride, row) + 8U * t;
    auto* streams = qpf2k_row(a.streams, a.streams_stride, row) + s * H + 8U * t;
    auto* normalized = qpf2k_row(a.normalized, a.normalized_stride, row) + s * H + 8U * t;
    const float gate = qpf2k_row(a.gates, a.gates_stride, row)[s];
    uint4 h[C];
    if constexpr (Merged) {
        const auto& operand = qpf2k_routed_operand(merge...);
        using Merge = typename std::remove_cvref_t<decltype(operand)>::form;
        const Qpf2kRoutedMergeRows& m = operand.rows;
        // Each wave merges and combines its own chunks (one owner per packet: an in-place combined output still
        // loads the shared packet before its store), then every wave reads the published row.
        unsigned error = 0U;
        if (m.status) error = m.status[std::uint64_t{strix::moe_merge::status_words_per_row} * row];
        if constexpr (Merge::zeroing) if (m.csr_status) error |= *m.csr_status;
        if (m.status_or && error && s == 0U && t == 0U) atomicOr(m.status_or, error);
        bool nonfinite = false;
        for (unsigned c = s; c < C; c += Geometry::streams) {
            std::uint32_t qw[4];
            nonfinite = qpf2k_routed_merge_packet<Merge, H>(m, row, 256U * c + 8U * t, error, qw) || nonfinite;
            const uint4 x = *reinterpret_cast<const uint4*>(hidden + 256U * c);
            const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w};
            std::uint32_t o[4];
#pragma unroll
            for (unsigned w = 0; w < 4U; ++w)
                o[w] = qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 0U), qpf2k_bf16(qw[w], 0U))) |
                    (qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 1U), qpf2k_bf16(qw[w], 1U))) << 16U);
            const auto packet = make_uint4(o[0], o[1], o[2], o[3]);
            combined_tile[32U * c + t] = packet;
            if (a.combined) *reinterpret_cast<uint4*>(qpf2k_row(a.combined, a.combined_stride, row) + 8U * t + 256U * c) = packet;
        }
        if (nonfinite && m.status_or) atomicOr(m.status_or, strix::moe_merge::projection_nonfinite);
        __syncthreads();
    } else if constexpr (Combine) {
        // In the LDS form wave 0 adds and rounds the row once, publishing the
        // same BF16 packets to the other waves and to the combined output.
        // An in-place combined output can replace either source exactly: the
        // owner of each packet loads both operands before writing that packet.
        const auto* routed = qpf2k_row(a.routed, a.routed_stride, row) + 8U * t;
        if (!SharedCombine || s == 0U) {
            auto* combined = qpf2k_row(a.combined, a.combined_stride, row) + 8U * t;
#pragma unroll
            for (unsigned c = 0; c < C; ++c) {
                const uint4 x = *reinterpret_cast<const uint4*>(hidden + 256U * c), q = *reinterpret_cast<const uint4*>(routed + 256U * c);
                const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w}, qw[4] = {q.x, q.y, q.z, q.w};
                std::uint32_t o[4];
#pragma unroll
                for (unsigned w = 0; w < 4U; ++w)
                    o[w] = qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 0U), qpf2k_bf16(qw[w], 0U))) |
                        (qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 1U), qpf2k_bf16(qw[w], 1U))) << 16U);
                const auto packet = make_uint4(o[0], o[1], o[2], o[3]);
                if constexpr (SharedCombine) {
                    combined_tile[32U * c + t] = packet;
                    if (a.combined) *reinterpret_cast<uint4*>(combined + 256U * c) = packet;
                } else h[c] = packet;
            }
        }
        // A null combined row stays private to this epilogue (no store, no aliasing).
        if (SharedCombine || a.combined) __syncthreads();
        if constexpr (!SharedCombine) {
            // The other waves must finish their reads before an aliased store.
            if (a.combined && s == 0U) {
                auto* combined = qpf2k_row(a.combined, a.combined_stride, row) + 8U * t;
#pragma unroll
                for (unsigned c = 0; c < C; ++c) *reinterpret_cast<uint4*>(combined + 256U * c) = h[c];
            }
        }
    } else {
#pragma unroll
        for (unsigned c = 0; c < C; ++c) h[c] = *reinterpret_cast<const uint4*>(hidden + 256U * c);
    }
    uint4 stored[C];
    float sum[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) sum[j] = 0.0F;
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        const uint4 x = *reinterpret_cast<const uint4*>(hyper + 256U * c);
        uint4 hidden_packet;
        if constexpr (Tiled) hidden_packet = combined_tile[32U * c + t];
        else hidden_packet = h[c];
        const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w};
        const std::uint32_t hw[4] = {hidden_packet.x, hidden_packet.y, hidden_packet.z, hidden_packet.w};
        std::uint32_t o[4];
#pragma unroll
        for (unsigned w = 0; w < 4U; ++w) {
            const std::uint32_t lo = qpf2k_round_bf16(qpf2k_fmac(qpf2k_bf16(xw[w], 0U), gate, qpf2k_bf16(hw[w], 0U)));
            const std::uint32_t hi = qpf2k_round_bf16(qpf2k_fmac(qpf2k_bf16(xw[w], 1U), gate, qpf2k_bf16(hw[w], 1U)));
            o[w] = lo | (hi << 16U);
            const float vlo = qpf2k_bf16(o[w], 0U), vhi = qpf2k_bf16(o[w], 1U);
            sum[2U * w] = qpf2k_fmac(sum[2U * w], vlo, vlo);
            sum[2U * w + 1U] = qpf2k_fmac(sum[2U * w + 1U], vhi, vhi);
        }
        stored[c] = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(streams + 256U * c) = stored[c];
        if constexpr (Recompute) {
            if (a.mirror) *reinterpret_cast<uint4*>(qpf2k_row(a.mirror, a.mirror_stride, row) + s * H + 8U * t + 256U * c) = stored[c];
        }
    }
    // r[v] = r[v + stride] + r[v] (the norm kernel's operand order), v = 8 t + j.
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        float v = sum[j];
        v = qpf2k_add(qpf2k_from_lane<16U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<8U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<4U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<2U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<1U>(v), v);
        sum[j] = v;
    }
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) sum[j] = qpf2k_add(sum[j + 4U], sum[j]);
#pragma unroll
    for (unsigned j = 0; j < 2U; ++j) sum[j] = qpf2k_add(sum[j + 2U], sum[j]);
    const float total = __shfl(qpf2k_add(sum[1], sum[0]), 0, 32);
    const float inverse = rsqrtf(total / static_cast<float>(a.hidden_size) + a.epsilon);
    if constexpr (Recompute) {
        if (t == 0U) a.recompute_inverse[std::uint64_t{Geometry::streams} * row + s] = inverse;
        return;
    }
    const float* weight = a.norm + s * H + 8U * t;
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        const std::uint32_t w[4] = {stored[c].x, stored[c].y, stored[c].z, stored[c].w};
        const float4 w0 = *reinterpret_cast<const float4*>(weight + 256U * c), w1 = *reinterpret_cast<const float4*>(weight + 256U * c + 4U);
        const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float n[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) n[j] = qpf2k_mul(qpf2k_mul(inverse, qpf2k_bf16(w[j / 2U], j % 2U)), nw[j]);
        *reinterpret_cast<float4*>(normalized + 256U * c) = make_float4(n[0], n[1], n[2], n[3]);
        *reinterpret_cast<float4*>(normalized + 256U * c + 4U) = make_float4(n[4], n[5], n[6], n[7]);
        if constexpr (NextInject) {
            auto* next = normalized_tile + s * H + 8U * t + 256U * c;
            reinterpret_cast<float4*>(next)[0] = make_float4(n[0], n[1], n[2], n[3]);
            reinterpret_cast<float4*>(next)[1] = make_float4(n[4], n[5], n[6], n[7]);
        }
        if constexpr (DownI8) {
            const auto offset = (std::uint64_t{row} * Geometry::streams + s) * H + 256U * c + 8U * t;
            store_hc_down_i8_packet(n, a.down_codes + offset, a.down_deltas + offset / 32U, t);
        }
    }
    if constexpr (NextInject) {
        __syncthreads();
        const auto* weights = a.next_inject + s * Geometry::streams * H;
        const auto value = hcw_injection_chain<Geometry>(normalized_tile, weights, t & 7U);
        if (t == 0U) qpf2k_row(a.next_gates, a.next_gates_stride, row)[s] = value;
    }
}
