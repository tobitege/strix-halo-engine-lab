// Included by the wide HC WMMA family after its shape and row adapters.
// The prepared bank keeps the signed Q8 codes and the original scale in separate,
// stage-major planes. No weight expansion or repack is submitted by a prompt.
template <class G>
__global__ void hcw_pack_down_i8_kernel(const unsigned char* raw, std::int8_t* codes, float* scales) {
    using Layout = ::strix::core::hc::DownI8Layout<G>;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Layout::blocks) return;
    const auto* src = raw + std::uint64_t{i} * 34U;
    const auto dst = Layout::block(i % G::stages, i / G::stages);
    __builtin_memcpy(codes + dst * G::k_step, src + 2U, G::k_step);
    scales[dst] = hcw_q8_scale(src);
}

// The same eight lane chains consume either the projection's normalized row
// or the fused norm producer's LDS row, in ascending K32 order.
template <class G>
__device__ __forceinline__ float hcw_injection_chain(const float* values, const float* weights, unsigned sub) {
    float v = 0.0F;
    for (unsigned stage = 0; stage < G::stages; ++stage) {
        const unsigned k = stage * G::k_step + 4U * sub;
        const auto x = *reinterpret_cast<const float4*>(values + k);
        const auto w = *reinterpret_cast<const float4*>(weights + k);
        v = fmaf(x.x, w.x, v);
        v = fmaf(x.y, w.y, v);
        v = fmaf(x.z, w.z, v);
        v = fmaf(x.w, w.w, v);
    }
    v = v + wide2_partner<1U>(v);
    v = v + wide2_partner<2U>(v);
    v = v + wide2_partner<4U>(v);
    return 2.0F * sigmoid(v / static_cast<float>(G::streams));
}

// Four waves own 64 outputs, each wave contracts 16 or 32 rows using the same
// signed K16 WMMA operation as dense Q8 x A8. A separate set of CTAs in the
// same grid keeps the injection's incumbent FP32 lane chains.
template <class G, unsigned TileRows>
__global__ __launch_bounds__(128) void hcw_projection_i8_kernel(HyperWideRows rows,
    const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
    const std::int8_t* __restrict__ weight_codes, const float* __restrict__ weight_scales,
    const float* __restrict__ inject, _Float16* __restrict__ low16) {
    using Layout = ::strix::core::hc::DownI8Layout<G>;
    namespace iu8 = ::strix::core::iu8_wmma;
    constexpr unsigned tiles = TileRows / 16U, col_blocks = G::rank / 64U;
    const unsigned row0 = blockIdx.y * TileRows, lane = threadIdx.x & 31U;
    if (blockIdx.x >= col_blocks) {
        const unsigned stream = blockIdx.x - col_blocks, sub = threadIdx.x & 7U;
        const auto* weights = inject + std::uint64_t{stream} * G::width;
        for (unsigned r = row0 + threadIdx.x / 8U; r < min(row0 + TileRows, rows.count); r += 16U) {
            const auto* values = wide_row(rows.normalized, rows.normalized_stride, r);
            const float value = hcw_injection_chain<G>(values, weights, sub);
            if (sub == 0U) wide_row(rows.injection, rows.injection_stride, r)[stream] = value;
        }
        return;
    }
    const unsigned col = blockIdx.x * 64U + threadIdx.x / 32U * 16U + (lane & 15U);
    const auto load = [](const std::int8_t* p) {
        iu8::Fragment fragment;
        __builtin_memcpy(&fragment, p, sizeof(fragment));
        return fragment;
    };
    hcw_v8f acc[tiles]{};
    for (unsigned stage = 0; stage < G::stages; ++stage) {
        const auto wb = Layout::block(stage, col);
        const auto* b = weight_codes + wb * G::k_step;
        const auto b0 = load(b), b1 = load(b + 16U);
        const float dw = weight_scales[wb];
#pragma unroll
        for (unsigned t = 0; t < tiles; ++t) {
            const unsigned start = row0 + t * 16U;
            const unsigned ar = min(start + (lane & 15U), rows.count - 1U);
            const auto* a = codes + std::uint64_t{ar} * G::width + stage * G::k_step;
            const auto dot = iu8::signed_k16(load(a + 16U), b1, iu8::signed_k16(load(a), b0, {}));
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = min(start + 2U * e + lane / 16U, rows.count - 1U);
                const float da = deltas[std::uint64_t{r} * G::stages + stage];
                acc[t][e] = fmaf(da * dw, static_cast<float>(dot[e]), acc[t][e]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < tiles; ++t)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r = row0 + 16U * t + 2U * e + lane / 16U;
            if (r >= rows.count) continue;
            const float scaled = acc[t][e] / static_cast<float>(G::streams);
            const float low = scaled * sigmoid(scaled);
            wide_row(rows.normalized, rows.normalized_stride, r)[G::width + col] = low;
            low16[std::uint64_t{r} * G::rank + col] = static_cast<_Float16>(low);
        }
}
