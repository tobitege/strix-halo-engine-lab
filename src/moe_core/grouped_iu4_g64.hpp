#pragma once
// Integer W4A4 g64 operand class of the grouped expert projections, the chain forms h128 / plain of Body::grouped_iu4a4 (the
// rot form is moe_core/grouped_iu4a4_csr.hpp; both share the image registry at the end of this header). (Home: shared moe_core contract, SDK-free; the HIP
// body is moe_core/hip_grouped_iu4_g64.hpp, a direct binding of the paired chain of core/moe_i4_chain.hpp on the tiled
// WMMA core, v_wmma_i32_16x16x16_iu4). Selected by the shared expert GEMM table (expert_gemm_select.hpp,
// Body::grouped_iu4a4): FAST / TURBO class only, bits differ from every FP16 form. Tier is decided by gate v2.
//
//   weights      once at load, every expert matrix (any stored GGUF type, dequantised to FP32 as the format defines) becomes
//                an IU4 g64 image (core/iu4.hpp tile order): per output column and K64 group one FP16 scale and 64 signed
//                nibbles in [-8, 7] (core::onfly::quantise_group: the policy's amax = fast full range rule, mse_clip =
//                the per-group clip search).
//   activations  on the fly, per row and K64 group: s = max|x| / 7 (1 when the group is zero), q = clamp(RNE(x / s), -7, 7)
//                (core/activation_quant.hpp iu4_quant128). Gate / up: the TOKEN rows, quantised once per prompt row in the
//                prologue launch. Down: h = activation(gate, up), quantised in the gate / up epilogue.
//   product      per output and K64 group an exact int32 sum of nibble products, flushed in ascending group order into an
//                FP32 total that starts at +0: total += float(sum) * (s_act * float(s_weight)) (separate multiply and add).
//
// The recipe (rotation, weight rule, which layers and projections run A4) comes from the model's W4A4 policy
// (strix/lowprec/a4_policy.hpp) through strix/moe/grouped_iu4_g64_class.hpp recipe() / layer_mode().
// Activation variants (expert_gemm::W4a4Activation, fixed at load because they select the image):
//   h128   each 128-input block of the activation row is rotated by the engine's Hadamard transform (core/hadamard.hpp,
//          orthonormal and symmetric) before the quantiser, and each 128-input block of every weight row is rotated the
//          same way before its quantiser: (xH)(Hw) = xw, so the product is preserved while an outlier spreads over the
//          block instead of setting its group's scale alone.
//   plain  the same quantisers on the unrotated values.
#include "core/iu4.hpp"
#include "core/iu4_onfly.hpp"
#include "strix/moe/grouped_iu4_g64_class.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::moe_core::grouped_iu4_g64 {

[[nodiscard]] constexpr int weight_rule(lowprec::a4::WeightRule rule) noexcept {
    return rule == lowprec::a4::WeightRule::mse_clip ? core::iu4_scale_rule_mse : core::iu4_scale_rule_fast_full;
}

// The transform of core/hadamard.hpp on 128 values, same FP32 operations in the same order (ascending strides, then one
// multiply by 2^-3.5): natural-order Walsh-Hadamard, out[i] = in[i] + in[i ^ s] for bit s clear, in[i ^ s] - in[i] set.
inline void hadamard128(float* v) noexcept {
    for (unsigned stride = 1U; stride < kBlock; stride *= 2U)
        for (unsigned i = 0; i < kBlock; ++i)
            if ((i & stride) == 0U) {
                const float a = v[i], b = v[i | stride];
                v[i] = a + b;
                v[i | stride] = a - b;
            }
    for (unsigned i = 0; i < kBlock; ++i) v[i] = v[i] * 0x1.6a09e6p-4f;
}

// Activation quantiser of one row (width % 128 == 0): q[width] in [-7, 7], s[width / 64]. The arithmetic of
// iu4_quant128 on each 128-value block (after hadamard128 for h128).
inline void quantise_row(const float* x, unsigned width, Activation activation, std::int8_t* q, float* s) {
    if (width == 0U || width % kBlock != 0U) throw std::invalid_argument("grouped iu4 g64: row width % 128 != 0");
    float v[kBlock];
    for (unsigned b = 0; b < width / kBlock; ++b) {
        for (unsigned i = 0; i < kBlock; ++i) v[i] = x[b * kBlock + i];
        if (activation == Activation::h128) hadamard128(v);
        for (unsigned g = 0; g < 2U; ++g) {
            float amax = 0.0F;
            for (unsigned i = 0; i < kGroup; ++i) amax = std::fmax(amax, std::fabs(v[g * kGroup + i]));
            const float scale = amax == 0.0F ? 1.0F : amax / 7.0F;
            for (unsigned i = 0; i < kGroup; ++i) {
                const int r = static_cast<int>(std::nearbyint(v[g * kGroup + i] / scale));
                q[b * kBlock + g * kGroup + i] = static_cast<std::int8_t>(r < -7 ? -7 : r > 7 ? 7 : r);
            }
            s[b * 2U + g] = scale;
        }
    }
}

// Weight image of one matrix. row(n, out): the K FP32 values of output n (the stored row, dequantised). codes:
// code_bytes(k, n) bytes, scales: scale_count(k, n) FP16 bit patterns. Outputs % 16 == 0, K % 128 == 0.
template <class Row>
inline void build_matrix(const Row& row, unsigned k, unsigned n, Activation activation, lowprec::a4::WeightRule rule,
                         std::uint8_t* codes, std::uint16_t* scales) {
    if (k == 0U || k % kBlock != 0U || n == 0U || n % 16U != 0U)
        throw std::invalid_argument("grouped iu4 g64: K % 128 == 0 and N % 16 == 0");
    std::vector<float> w(k);
    int q[kGroup];
    for (unsigned c = 0; c < n; ++c) {
        row(c, w.data());
        if (activation == Activation::h128)
            for (unsigned b = 0; b < k / kBlock; ++b) hadamard128(w.data() + b * kBlock);
        for (unsigned g = 0; g < k / kGroup; ++g) {
            scales[std::size_t{c} * (k / kGroup) + g] = core::onfly::quantise_group(w.data() + g * kGroup, weight_rule(rule), q);
            for (unsigned j = 0; j < kGroup; j += 2U)
                codes[core::iu4_weight_byte(static_cast<int>(g * kGroup + j), static_cast<int>(c), static_cast<int>(n))] =
                    static_cast<std::uint8_t>((static_cast<unsigned>(q[j]) & 15U) | ((static_cast<unsigned>(q[j + 1]) & 15U) << 4U));
        }
    }
}
[[nodiscard]] inline int weight_code(const std::uint8_t* codes, unsigned k, unsigned col, unsigned n) noexcept {
    return core::iu4_unpack(codes[core::iu4_weight_byte(static_cast<int>(k), static_cast<int>(col), static_cast<int>(n))],
                            static_cast<int>(k & 1U));
}

// CPU integer reference of one output: the product rule above. Compile without FP contraction.
[[nodiscard]] inline float dot(const std::int8_t* aq, const float* as, const std::uint8_t* codes, const std::uint16_t* scales,
                               unsigned k, unsigned n, unsigned col) noexcept {
    float total = 0.0F;
    for (unsigned g = 0; g < k / kGroup; ++g) {
        std::int32_t sum = 0;
        for (unsigned i = 0; i < kGroup; ++i) sum += int{aq[g * kGroup + i]} * weight_code(codes, g * kGroup + i, col, n);
        const float sw = core::onfly::f16_bits_to_f32(scales[std::size_t{col} * (k / kGroup) + g]);
        const float scale = as[g] * sw;
        const float term = static_cast<float>(sum) * scale;
        total = total + term;
    }
    return total;
}

// Resident images of one layer's experts (device addresses).
// Chain forms (h128 / plain): matrix m = 0 gate, 1 up (K = hidden, N = intermediate), 2 down (K = intermediate,
// N = hidden); expert e at codes[m] + e * code_bytes, scales[m] + e * scale_count.
// Rot form (moe_core/grouped_iu4a4_csr.hpp): codes[0] / steps[0] = the paired gate / up image (K = hidden, N = 2 x
// intermediate), codes[2] / steps[1] = down; expert e at codes + e * code_bytes, steps + e * rot_step_count. gate_inv_s:
// optional [hidden], the 1 / s of a gate / up smoothing fold.
// Streamed rot layer (grouped_iu4a4_csr::hip::enqueue_stream_gguf): codes[0] / codes[2] are null, the resident part is the
// step table steps[0] (gate / up steps, then down steps at steps[1]) and the folds; the codes are encoded into `scratch` (one
// layer scratch shared by every layer) from the stored expert tensors right before the pass. `scratch` null: the layer is resident.
struct StreamSource {
    const std::uint8_t* gate{}, *up{}, *down{};         // stored expert banks (device)
    std::size_t gate_up_expert_bytes{}, gate_up_row_bytes{}, down_expert_bytes{}, down_row_bytes{};
    std::uint32_t gate_up_type{}, down_type{};          // ggml types
    const float* gate_s{};                              // [hidden] gate / up input factors (null: no fold)
    const float* down_inv{};                            // [experts][intermediate] 1 / s (null: no down fold)
    const float* down_s{};                              // [experts][intermediate] s
    std::uint8_t* scratch{};
};
struct LayerImage {
    const std::uint8_t* codes[3]{};
    const std::uint16_t* scales[3]{};
    const float* steps[2]{};
    const float* gate_inv_s{};
    unsigned experts{}, hidden{}, intermediate{};
    Activation activation{};
    bool down_a4{};  // false: gate / up only (LayerMode::gate_up), the down members are null
    bool smooth_down{};  // the calibrated down smoothing is folded into the up rows and the down columns of this image
    StreamSource stream{};
};
// The images of a model, found by the resident addresses of the stored tensors they were built from.
struct Model {
    struct Layer {
        std::uintptr_t gate{}, up{}, down{};
        LayerImage image{};
    };
    Activation activation{};
    lowprec::a4::WeightRule weight{};
    Arm arm{};
    std::uint64_t bytes{};
    std::uint32_t streamed_layers{};                    // rot layers whose codes are streamed (LayerImage::stream)
    std::uint64_t scratch_bytes{};                      // the shared stream scratch
    std::uint32_t smoothed_down{}, smoothed_gate_up{};  // layers whose image carries a calibrated smoothing fold
    std::vector<Layer> layers;
    std::vector<std::shared_ptr<void>> owners;  // device allocations
    [[nodiscard]] const LayerImage* find(std::uintptr_t gate, std::uintptr_t up, std::uintptr_t down, unsigned experts,
                                         unsigned hidden, unsigned intermediate) const noexcept {
        for (const auto& l : layers)
            if (l.gate == gate && l.up == up && l.down == down && l.image.experts == experts && l.image.hidden == hidden &&
                l.image.intermediate == intermediate)
                return &l.image;
        return nullptr;
    }
};

// Device workspace of one pass over `rows` prompt rows and `assignments` routed (row, slot) pairs, 256-byte aligned
// parts: tile list and its count, the token A4 image, the down A4 image, the FP32 gate rows of the paired launch.
constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255U) / 256U * 256U; }
struct Workspace {
    std::size_t tiles{}, count{}, token_codes{}, token_scales{}, down_codes{}, down_scales{}, gate{}, bytes{};
};
[[nodiscard]] constexpr Workspace workspace(unsigned rows, unsigned assignments, unsigned max_tiles, unsigned hidden,
                                            unsigned intermediate) noexcept {
    Workspace w{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    w.tiles = take(std::size_t{max_tiles} * 12U);
    w.count = take(4U);
    w.token_codes = take(std::size_t{rows} * (hidden / 2U));
    w.token_scales = take(std::size_t{rows} * (hidden / kGroup) * 4U);
    w.down_codes = take(std::size_t{assignments} * (intermediate / 2U));
    w.down_scales = take(std::size_t{assignments} * (intermediate / kGroup) * 4U);
    w.gate = take(std::size_t{assignments} * intermediate * 4U);
    w.bytes = at;
    return w;
}
// Tile plan of a pass: tiles of at most 128 rows (plan 2) when the call averages >= 64 rows per expert, else 64 (plan 1).
[[nodiscard]] constexpr int plan(std::uint64_t assignments, unsigned experts) noexcept {
    return assignments >= std::uint64_t{64U} * experts ? 2 : 1;
}
[[nodiscard]] constexpr unsigned tile_rows(int plan) noexcept { return plan == 2 ? 128U : 64U; }

}  // namespace strix::moe_core::grouped_iu4_g64
