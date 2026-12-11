#pragma once
// HIP body of the integer W4A4 g64 grouped expert class (contract: moe_core/grouped_iu4_g64.hpp). No kernel of its own
// for the GEMMs: the paired gate / up launch and the down launch are the shared chain of core/moe_i4_chain.hpp (tiled
// WMMA core, PackedIU4 operand, v_wmma_i32_16x16x16_iu4) with a direct binding (Binding::kDirect). This header adds the
// two small launches a model adapter needs around it: the tile list from the adapter's plan and the token A4 image.
//
// View (the model adapter; trivially copyable, device members):
//   const std::uint32_t* token_rows() const          position -> prompt row (host + device)
//   unsigned tile_count() const                      tiles of the plan, 0 when the plan failed
//   core::IU4GroupTile tile(unsigned t) const        {expert, first position, rows <= the plan's tile rows}
//   float input(unsigned row, unsigned k) const      FP32 value of input k of prompt row `row`
//   void fail_row(unsigned row) const                a non-finite input / activation of that prompt row
//   float activation(unsigned pos, float g, float u) const   the expert nonlinearity of position pos
//   float* output(unsigned pos) const                the FP32 output row (hidden values) of position pos
//   float round(float v) const                       the stored form of one output value
//   void store_activation(unsigned pos, unsigned col, const float (&h)[4]) const
//        gate / up only launches: this lane's activation values at channels col + lane + 32 j (the caller's down input)
#include "core/activation_quant.hpp"
#include "core/hadamard.hpp"
#include "core/moe_i4_chain.hpp"
#include "core/wmma_tiled.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "strix/hip/legacy_launch.hpp"

namespace strix::moe_core::grouped_iu4_g64::hip {

template <unsigned Hidden, unsigned Inter, bool Rotate, class View, bool DownImage = true>
struct Binding {
    static constexpr unsigned H = Hidden, I = Inter;
    static constexpr bool kDirect = true, kRotate = Rotate, kDownImage = DownImage;
    View v;
    __host__ __device__ __forceinline__ const std::uint32_t* map() const { return nullptr; }
    __host__ __device__ __forceinline__ const std::uint32_t* input_map() const { return v.token_rows(); }
    __device__ __forceinline__ unsigned pair(unsigned pos) const { return pos; }
    __device__ __forceinline__ float activation(unsigned pos, float g, float u) const { return v.activation(pos, g, u); }
    __device__ __forceinline__ void contribution(unsigned pos, unsigned col, const float (&x)[4]) const {
        float* row = v.output(pos) + col + (threadIdx.x & 31U);
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) row[32U * j] = v.round(x[j]);
    }
    __device__ __forceinline__ void store_activation(unsigned pos, unsigned col, const float (&h)[4]) const {
        v.store_activation(pos, col, h);
    }
};

template <class View>
__global__ __launch_bounds__(256) void tiles_kernel(View v, core::IU4GroupTile* tiles, std::uint32_t* count, unsigned max_tiles) {
    const unsigned t = blockIdx.x * 256U + threadIdx.x;
    const unsigned planned = v.tile_count(), live = planned <= max_tiles ? planned : 0U;
    if (t == 0U) *count = live;
    if (t < live) tiles[t] = v.tile(t);
}

// Token A4 image: one wave per (prompt row, 128-input block). A non-finite input fails its row (the quantiser then
// stores finite codes of an undefined value; the row's status is what the caller reads).
template <unsigned Hidden, bool Rotate, class View>
__global__ __launch_bounds__(256) void token_image_kernel(View v, unsigned rows, std::uint8_t* q, float* s) {
    constexpr unsigned blocks = Hidden / kBlock;
    const unsigned item = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (item >= rows * blocks) return;
    const unsigned r = item / blocks, col = (item % blocks) * kBlock;
    float x[4];
    bool bad = false;
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) {
        x[j] = v.input(r, col + lane + 32U * j);
        bad = bad || !isfinite(x[j]);
    }
    if (bad) v.fail_row(r);
    if constexpr (Rotate) core::hadamard128(x, lane);
    core::iu4_quant128(x, q + std::size_t{r} * (Hidden / 2U), s + std::size_t{r} * (Hidden / kGroup), col, lane);
}

struct Status {
    hipError_t status;
    const char* stage;
};

// One pass on stream s: tile list, token image, paired gate / up (activation + down A4 image in its epilogue), down
// (stores view.output). `ws`: workspace(rows, assignments, max_tiles, Hidden, Inter) bytes, 256-byte aligned.
// A kernel form the device does not admit (scratch use or residency below four waves) is refused before its launch
// (hipErrorNotSupported from the chain); the caller treats any failure as a failed step. between(): after the paired
// launch is enqueued.
// Down = false (an image without down, LayerMode::gate_up): tile list, token image and the paired gate / up whose
// epilogue calls view.store_activation; the caller runs its own down on those values. between() is not called.
template <unsigned Hidden, unsigned Inter, bool Rotate, bool Down, class View, class Between>
inline Status launch(const View& view, const LayerImage& image, unsigned rows, unsigned assignments, unsigned max_tiles,
                     int plan, std::uint8_t* ws, hipStream_t s, Between between) {
    static_assert(supported(Hidden, Inter), "geometry outside grouped_iu4_g64::kGeometries");
    if (!ws || reinterpret_cast<std::uintptr_t>(ws) % 256U != 0U || rows == 0U || assignments == 0U || max_tiles == 0U ||
        (plan != 1 && plan != 2) || image.hidden != Hidden || image.intermediate != Inter || image.experts == 0U ||
        image.activation != (Rotate ? Activation::h128 : Activation::plain) || (Down && !image.down_a4))
        return {hipErrorInvalidValue, "w4a4 admission"};
    for (unsigned m = 0; m < (Down ? 3U : 2U); ++m)
        if (!image.codes[m] || !image.scales[m] || reinterpret_cast<std::uintptr_t>(image.codes[m]) % 16U != 0U)
            return {hipErrorInvalidValue, "w4a4 image"};
    const Workspace w = workspace(rows, assignments, max_tiles, Hidden, Inter);
    auto* tiles = reinterpret_cast<core::IU4GroupTile*>(ws + w.tiles);
    auto* count = reinterpret_cast<std::uint32_t*>(ws + w.count);
    auto* gq = ws + w.token_codes;
    auto* gs = reinterpret_cast<float*>(ws + w.token_scales);
    auto* aq = ws + w.down_codes;
    auto* as = reinterpret_cast<float*>(ws + w.down_scales);
    auto* gate = reinterpret_cast<float*>(ws + w.gate);
    static_assert(sizeof(core::IU4GroupTile) == 12U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tiles_kernel<View>), dim3((max_tiles + 255U) / 256U), dim3(256), 0, s, view, tiles, count, max_tiles);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 tile list"};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (token_image_kernel<Hidden, Rotate, View>), dim3((rows * (Hidden / kBlock) + 7U) / 8U), dim3(256), 0, s,
                         view, rows, gq, gs);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 token image"};
    core::moe_i4::Weights weights{};
    for (unsigned m = 0; m < (Down ? 3U : 2U); ++m) {
        const unsigned k = m == 2U ? Inter : Hidden, n = m == 2U ? Hidden : Inter;
        weights.q[m] = image.codes[m];
        weights.s[m] = reinterpret_cast<const _Float16*>(image.scales[m]);
        weights.svh[m] = nullptr;
        weights.q_stride[m] = code_bytes(k, n);
        weights.s_stride[m] = scale_count(k, n);
    }
    using B = Binding<Hidden, Inter, Rotate, View, Down>;
    const B binding{view};
    const auto paired = plan == 2
        ? core::moe_i4::launch<2, true, true, B>(binding, weights, tiles, count, max_tiles, gq, gs, aq, as, gate, s)
        : core::moe_i4::launch<1, true, true, B>(binding, weights, tiles, count, max_tiles, gq, gs, aq, as, gate, s);
    if (paired != hipSuccess) return {paired, "w4a4 paired gate/up"};
    if constexpr (!Down) return {hipSuccess, "w4a4 paired gate/up"};
    between();
    const auto down = plan == 2
        ? core::moe_i4::launch<2, false, false, B>(binding, weights, tiles, count, max_tiles, nullptr, nullptr, aq, as, nullptr, s)
        : core::moe_i4::launch<1, false, false, B>(binding, weights, tiles, count, max_tiles, nullptr, nullptr, aq, as, nullptr, s);
    return {down, "w4a4 down"};
}

}  // namespace strix::moe_core::grouped_iu4_g64::hip
