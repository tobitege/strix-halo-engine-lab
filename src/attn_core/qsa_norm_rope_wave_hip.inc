// STRIX_QPF2K_QSA bit 2: qsa_index::norm_rope_group_kernel with one wave per (row, head) and no workgroup barriers.
// Lane l holds features l + 32j (j < dim / 32). The LDS tree reduction[f] += reduction[f + stride] (stride dim / 2 .. 1)
// is, for strides >= 32, the in-lane pairs (j, j + stride / 32) and, for 16 .. 1, lane l plus lane l + stride
// (__shfl_down): the same pairs in the same order (own + upper). mean, inv_rms, the weighted BF16 rounding and the
// rotation (partner feature f + half or f - half, half = rotary_dim / 2 is a multiple of 32: the same lane) are
// norm_rope_group_kernel's statements. grid (ceil(waves / 8)), block 256; waves = Rows x (heads[0] + heads[1] + heads[2]).
// The squares are rounded before the tree (production stores them to LDS): no contraction here. Every lane gets the sum.
__device__ __forceinline__ float wave_square_sum(const float (&input)[8], unsigned J) {
#pragma clang fp contract(off)
    float sq[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) sq[j] = input[j] * input[j];
    // strides head_dim / 2 .. 32 in lane
#pragma unroll
    for (unsigned d = 4U; d > 0U; d >>= 1U)
        if (d < J)
#pragma unroll
            for (unsigned j = 0; j < d; ++j) sq[j] += sq[j + d];
    float x = sq[0];
#pragma unroll
    for (unsigned d = 16U; d > 0U; d >>= 1U) x += __shfl_down(x, d, 32);
    return __shfl(x, 0, 32);
}
struct KeepNormRows {
    __device__ void operator()(unsigned, std::uint64_t, float) const {}
};

template <bool Compact>
struct AppendNormKv {
    std::uint16_t* cache;
    const float* value;
    unsigned width;

    __device__ void operator()(unsigned set, std::uint64_t feature, float key) const {
        if (set != 2U) return;
        cache[feature] = float_to_bf16(key);
        cache[width + feature] = float_to_bf16(ConstRoundedStageImage{value, Compact}[feature]);
    }
};

template <bool Compact, SmallWeightKind Kind, unsigned Rows, class Append>
__device__ __forceinline__ void norm_rope_wave(const qsa_index::NormGroupViews<Rows>& views,
    unsigned row, unsigned head, unsigned lane, float epsilon, unsigned rotary_dim,
    const float2* coefficients, Append append) {
    unsigned s = 0;
    while (s < 2U && head >= views.heads[s]) head -= views.heads[s++];
    const auto head_dim = views.dim[s];
    const RoundedStageImage values{views.values[s][row], Compact && s != 0U};
    const auto base = static_cast<std::uint64_t>(head) * views.stride[s];
    const unsigned J = head_dim / 32U; // 1 .. 8 (head_dim a power of two, 32 .. 256; checked by the caller)
    float input[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) input[j] = j < J ? values[base + lane + 32U * j] : 0.0F;
    const float total = wave_square_sum(input, J);
    const float mean = total / static_cast<float>(head_dim) + epsilon;
    const float inv_rms = rsqrtf(mean);
    float src[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) src[j] = j < J ? round_bf16(input[j] * inv_rms * load_small_weight<Kind>(views.weights[s], lane + 32U * j)) : 0.0F;
    const auto half = rotary_dim / 2U;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        if (j >= J) continue;
        const unsigned feature = lane + 32U * j;
        float result = src[j];
        if (feature < rotary_dim) {
            const auto pair = feature % half;
            const float2 cs = coefficients[pair];
            const float cosine = cs.x;
            const float sine = cs.y;
            const unsigned hj = half / 32U;
            const auto at = [&](unsigned k) { float v = 0.0F;
#pragma unroll
                for (unsigned i = 0; i < 8U; ++i) if (i == k) v = src[i];
                return v; };
            if (feature < half) result = src[j] * cosine - at(j + hj) * sine;
            else result = src[j] * cosine + at(j - hj) * sine;
        }
        const float rounded = round_bf16(result);
        values[base + feature] = rounded;
        append(s, base + feature, rounded);
    }
}

template <bool Compact, SmallWeightKind Kind, unsigned Rows, bool Batch>
__device__ __forceinline__ void norm_rope_wave_form(const qsa_index::NormGroupViews<Rows>& single, float epsilon, std::uint32_t rotary_dim,
    const qsa_index::NormGroupViews<Rows>* groups) {
    const auto& views = [&]() -> const qsa_index::NormGroupViews<Rows>& {
        if constexpr (Batch) return groups[blockIdx.y];
        else return single;
    }();
    const unsigned lane = threadIdx.x % 32U;
    const unsigned heads_total = views.heads[0] + views.heads[1] + views.heads[2];
    const unsigned wave = blockIdx.x * 8U + threadIdx.x / 32U;
    if (wave >= Rows * heads_total) return;
    const unsigned row = wave / heads_total;
    const unsigned head = wave % heads_total;
    const auto half = rotary_dim / 2U;
    norm_rope_wave<Compact, Kind>(views, row, head, lane, epsilon, rotary_dim,
        views.table + static_cast<std::uint64_t>(row) * half, KeepNormRows{});
}

template <SmallWeightKind Kind, unsigned Rows, bool Batch = false>
__global__ __launch_bounds__(256) void norm_rope_wave_kernel(qsa_index::NormGroupViews<Rows> single, float epsilon, std::uint32_t rotary_dim,
    const qsa_index::NormGroupViews<Rows>* groups = nullptr) {
    norm_rope_wave_form<false, Kind, Rows, Batch>(single, epsilon, rotary_dim, groups);
}

template <SmallWeightKind Kind, unsigned Rows, bool Batch = false>
__global__ __launch_bounds__(256) void norm_rope_wave_kernel_compact(qsa_index::NormGroupViews<Rows> single, float epsilon, std::uint32_t rotary_dim,
    const qsa_index::NormGroupViews<Rows>* groups = nullptr) {
    norm_rope_wave_form<true, Kind, Rows, Batch>(single, epsilon, rotary_dim, groups);
}

// Single-group launches need only the two untouched inputs in addition to the norm
// views. The batched form reads the existing stage descriptors directly.
template <unsigned Rows> struct NormAppendRows {
    const float* index_key[Rows];
    const float* v[Rows];
    std::uint16_t* journal;
};

// One wave per (token, head), the separate wave launch's mapping (wave_blocks: packed across rows),
// plus the K/V append of the stored values and the raw index key store. The rotary coefficients
// come from the group's rope_table_kernel table (views.table, launched first on the same stream),
// the separate path's own source: no per-block trigonometry, no LDS and no workgroup barrier.
// The (row, head 0) wave stores the row's raw index key after its own norm work.
// Both storage forms are stamped with the body inside the kernel, so the views are read from the kernel argument
// segment: a shared __forceinline__ form taking the by-value views by reference left a private copy of the views
// (2 KB per lane; views.values[s] is selected per head).
#define STRIX_QSA_NORM_ROPE_APPEND_KERNEL(NAME, COMPACT) \
template <SmallWeightKind Kind, unsigned Rows, bool Batch = false> \
__global__ __launch_bounds__(256) void NAME(qsa_index::NormGroupViews<Rows> single, \
    NormAppendRows<Rows> single_store, float epsilon, unsigned rotary_dim, \
    std::uint16_t* raw_state, std::uint16_t* kv_state, unsigned index_dim, unsigned kv_width, \
    const qsa_index::NormGroupViews<Rows>* groups = nullptr, const QsaRowsStoreViews<Rows>* stores = nullptr) { \
    namespace append = attn::norm_rope_append; \
    constexpr bool Compact = COMPACT; \
    const auto& views = [&]() -> const auto& { \
        if constexpr (Batch) return groups[blockIdx.y]; \
        else return single; \
    }(); \
    const auto& store = [&]() -> const auto& { \
        if constexpr (Batch) return stores[blockIdx.y]; \
        else return single_store; \
    }(); \
    const unsigned lane = threadIdx.x % append::lanes; \
    const unsigned heads = views.heads[0] + views.heads[1] + views.heads[2]; \
    const unsigned wave = blockIdx.x * append::waves_per_block + threadIdx.x / append::lanes; \
    if (wave >= Rows * heads) return; \
    const unsigned row = wave / heads; \
    const unsigned head = wave % heads; \
    const auto position = views.position[row]; \
    norm_rope_wave<Compact, Kind>(views, row, head, lane, epsilon, rotary_dim, \
        views.table + static_cast<std::uint64_t>(row) * (rotary_dim / 2U), \
        AppendNormKv<Compact>{kv_state + append::kv_row_offset(position, kv_width), store.v[row], kv_width}); \
    if (head == 0U) \
        for (unsigned feature = lane; feature < index_dim; feature += append::lanes) \
            qsa_store_raw_key<Rows>(store.index_key[row], raw_state, store.journal, position, row, index_dim, feature); \
}
STRIX_QSA_NORM_ROPE_APPEND_KERNEL(norm_rope_append_kernel, false)
STRIX_QSA_NORM_ROPE_APPEND_KERNEL(norm_rope_append_kernel_compact, true)
#undef STRIX_QSA_NORM_ROPE_APPEND_KERNEL
