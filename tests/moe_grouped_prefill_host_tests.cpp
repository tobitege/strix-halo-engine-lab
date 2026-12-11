#include "moe_core/grouped_policy.hpp"
#include "moe_core/kquant_code_operand.hpp"
#include "core/wmma_tiled_panel_plan.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/moe/wave_rows.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <span>

using namespace strix::moe_core;
struct HostDecodeOps { static constexpr unsigned marker = 7U; };
using Q4 = GroupedWeightDecode<GroupedWeightFormat::q4_k, HostDecodeOps>;
using Q2 = GroupedWeightDecode<GroupedWeightFormat::q2_k, HostDecodeOps>;
using IQX = GroupedWeightDecode<GroupedWeightFormat::iq2_xxs, HostDecodeOps>;
using IQS = GroupedWeightDecode<GroupedWeightFormat::iq2_s, HostDecodeOps>;
// Native Q4_K gate/up at H=3072 and native Q5_1 down at I=512, with a top-8 R16 dot image.
static_assert(moe_exact_cohort_weight_tile_bytes(16U, 512U, 12U * 144U) == 13824U);
static_assert(moe_exact_cohort_weight_tile_bytes(16U, 3072U, 16U * 24U, 4096U) == 3072U);
static_assert(moe_exact_cohort_weight_tile_bytes(8U, 512U, 144U) == 0U);
static_assert(moe_exact_cohort_weight_tile_bytes(33U, 512U, 144U) == 0U);
static_assert(moe_exact_cohort_weight_tile_bytes(16U, 511U, 144U) == 0U);
static_assert(moe_exact_cohort_weight_tile_bytes(16U, 512U, 143U) == 0U);
static_assert(moe_exact_cohort_weight_tile_bytes(16U, 512U, 144U, 24U * 1024U) == 0U);
static_assert(!GroupedPrefillCore<Q4>::xor64);
static_assert(GroupedPrefillCore<Q4>::WeightDecode::marker == 7U);
static_assert(Q2::format != Q4::format && IQX::format != IQS::format);
static_assert(GroupedLdsRing<>::pitch == 72U);
using Xor = GroupedLdsRing<GroupedPrefillPolicy<true>>;
static_assert(Xor::pitch == 64U);
static_assert((64U+256U)*Xor::pitch*2U == 40960U);
static_assert((64U+256U)*GroupedLdsRing<>::pitch*2U == 46080U);
template<GroupedWeightFormat Format> constexpr bool trait_case() {
    using Decode = GroupedWeightDecode<Format, HostDecodeOps>;
    using Core = GroupedPrefillCore<Decode>;
    return Core::WeightDecode::format == Format && !Core::xor64;
}
static_assert(trait_case<GroupedWeightFormat::q4_k>());
static_assert(trait_case<GroupedWeightFormat::q5_k>());
static_assert(trait_case<GroupedWeightFormat::q2_k>());
static_assert(trait_case<GroupedWeightFormat::q5_1>());
static_assert(trait_case<GroupedWeightFormat::q8_0>());
static_assert(trait_case<GroupedWeightFormat::q2_0>());
static_assert(trait_case<GroupedWeightFormat::iq2_xxs>());
static_assert(trait_case<GroupedWeightFormat::iq2_s>());
static_assert(trait_case<GroupedWeightFormat::iq3_xxs>());
static_assert(trait_case<GroupedWeightFormat::iq3_s>());
static_assert(trait_case<GroupedWeightFormat::iq4_xs>());
static_assert(trait_case<GroupedWeightFormat::iq4_nl>());

constexpr bool mapping_matches() {
    // Every half, including both fragment halves, occupies the original slot.
    for (unsigned row = 0U; row < 256U; ++row) {
        bool seen[64]{};
        for (unsigned half = 0U; half < 64U; ++half) {
            const unsigned old = row*64U+((half/8U)^(row%8U))*8U+half%8U;
            const unsigned got = Xor::offset(row, half);
            if (got != old || got/64U != row || seen[got%64U]) return false;
            seen[got%64U] = true;
            if (GroupedLdsRing<>::offset(row, half) != row*72U+half) return false;
        }
    }
    return true;
}

static_assert(mapping_matches());
namespace {
namespace codes = strix::moe_core::kquant_code;
namespace bf16 = strix::numeric::bf16_bits;
namespace panels = strix::core::wmma_panel;
static_assert(codes::ways({0U, 0U, 8U, 8U, 16U, 1U, 2U, 3U}) == 3U);

float round_bf16(float value) {
    return bf16::bf16_to_float(bf16::float_to_bf16(value));
}

struct Projection {
    float code = 0.0F, reference = 0.0F, reference_operand = 0.0F, negative = 0.0F;
    float magnitude = 0.0F, operand_drift = 0.0F;

    bool agrees() const {
        return std::abs(code - reference_operand) <= 2.0e-5F * (1.0F + magnitude);
    }
};

Projection project(std::span<const float> input, std::span<const float> reference_input,
                   unsigned type, unsigned expert, unsigned column) {
    Projection out;
    const unsigned period = type == 14U ? 16U : 32U;
    for (unsigned start = 0; start < input.size(); start += period) {
        const unsigned g = start / period;
        const float d = g < input.size() / (2U * period) ? 0.00390625F : 0.0068359375F;
        const float dm = 0.001953125F;
        const unsigned sc = 5U + (g + expert) % 17U, mn = 3U + g % 7U;
        const int signed_scale = static_cast<int>((g + expert) % 31U) - 19;
        const auto coeff = type == 14U ? codes::Affine{codes::q6_scale(d, signed_scale), 0.0F} :
            type == 8U ? codes::Affine{d, 0.0F} : codes::affine(d, dm, sc, mn);
        float dot = 0.0F, sum = 0.0F;
        for (unsigned k = start; k < start + period; ++k) {
            const unsigned bits = (k * 7U + expert + g * 5U + column * 13U) % 256U;
            const int q = type == 8U ? static_cast<int>(bits) - 128 : type == 14U ? static_cast<int>(bits % 64U) - 32
                : static_cast<int>(bits % (type == 12U ? 16U : 32U));
            const float qf = static_cast<float>(q);
            const float weight = type == 8U ? d * qf : type == 14U ? (d * static_cast<float>(signed_scale)) * qf
                : std::fma(d * static_cast<float>(sc), qf, -(dm * static_cast<float>(mn)));
            out.reference = std::fma(weight, reference_input[k], out.reference);
            out.reference_operand = std::fma(weight, input[k], out.reference_operand);
            out.magnitude += std::abs(weight * input[k]);
            out.operand_drift += std::abs(weight * (reference_input[k] - input[k]));
            const float code = type == 14U ? 4.0F * qf : qf;
            dot = std::fma(input[k], round_bf16(code), dot);
            sum += input[k];
        }
        out.code = codes::fold_affine(out.code, coeff, dot, sum);
        out.negative = codes::fold_affine(out.negative, {coeff.scale, 0.0F}, dot, sum);
    }
    return out;
}

float swiglu(float gate, float up) {
    return (gate / (1.0F + std::exp(-gate))) * up;
}

// A two-superblock input feeds gate/up, SwiGLU, down, and the ascending slot
// merge. The Q8_0 shared contribution appears in each row; the other expert
// changes by row. Compare a 24-row tail against the complete FP32 chain.
bool code_chain() {
    constexpr unsigned rows = 24U, width = 512U, intermediate = 256U;
    for (unsigned type : {12U, 13U, 14U}) {
        std::array<float, rows + 1U> result{};
        result.back() = -12345.0F;
        unsigned negative_hits = 0U;
        for (unsigned r = 0; r < rows; ++r) {
            std::array<float, width> x{};
            for (unsigned k = 0; k < width; ++k)
                x[k] = round_bf16(static_cast<float>(static_cast<int>((r + k) % 29U) - 9) / 32.0F);
            float reference = 0.0F, candidate = 0.0F, rounding_budget = 0.0F;
            bool negative = false;
            for (unsigned slot = 0; slot < 2; ++slot) {
                const unsigned expert = slot ? 1U + r % 3U : 0U;
                const float route = slot ? 0.25F : 1.0F;
                const unsigned gate_type = slot ? (type == 14U ? 12U : type) : 8U;
                const unsigned down_type = slot ? type : 8U;
                std::array<float, intermediate> h{}, reference_h{};
                for (unsigned c = 0; c < intermediate; ++c) {
                    const auto gate = project(x, x, gate_type, expert, c);
                    const auto up = project(x, x, gate_type, expert, c + intermediate);
                    if (!gate.agrees() || !up.agrees()) return false;
                    h[c] = round_bf16(swiglu(gate.code, up.code));
                    reference_h[c] = swiglu(gate.reference, up.reference);
                    if (slot && c == 0U) negative = std::abs(gate.negative - gate.reference) > 0.01F;
                }
                const auto down = project(h, reference_h, down_type, expert, r % 3U);
                if (!down.agrees()) return false;
                reference = std::fma(route, down.reference, reference);
                candidate = std::fma(route, down.code, candidate);
                rounding_budget += route * (down.operand_drift + 2.0e-5F * (1.0F + down.magnitude));
            }
            result[r] = candidate;
            if (std::abs(result[r] - reference) > rounding_budget + 2.0e-5F) return false;
            if (negative) ++negative_hits;
        }
        if (result.back() != -12345.0F || negative_hits != rows) return false;
    }
    return true;
}
}

int main() {
    using Panel = panels::Tile<panels::WeightClass::gate_up_q4k, panels::Width::rows64>;
    constexpr auto linear = codes::panel_lds_census(Panel::pitch / 8U, false);
    constexpr auto xor_slots = codes::panel_lds_census(Panel::pitch / 8U, true);
    std::printf("MoE panel LDS b128 model (read/gate_a/down_a/b): linear %u/%u/%u/%u XOR %u/%u/%u/%u\n",
        linear.reads, linear.gate_writes, linear.down_writes, linear.code_writes,
        xor_slots.reads, xor_slots.gate_writes, xor_slots.down_writes, xor_slots.code_writes);
    const bool formats = strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 12U, 14U) &&
        strix::moe_q4k_a8::kquant_f16_weights_supported(13U, 13U, 13U) &&
        !strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 13U, 14U) &&
        !strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 12U, 8U);
    // Prompt envelope admission: every K-quant triplet keeps exactly its former answer (weights and geometry), and the
    // only added triplet is Q4_K gate/up + Q5_1 down inside the multi-row geometry (the f16x Q5_1 down body's gate).
    namespace a8 = strix::moe_q4k_a8;
    const a8::Geometry qwen4{2048U, 512U, 256U, 8U}, wide{2048U, 1024U, 256U, 8U}, odd{2048U, 384U, 256U, 8U},
        k12{2048U, 512U, 256U, 12U}, tall{4096U, 512U, 256U, 8U};
    bool envelope = true;
    unsigned added = 0U;
    for (unsigned g = 0U; g < 32U; ++g)
        for (unsigned u = 0U; u < 32U; ++u)
            for (unsigned d = 0U; d < 32U; ++d)
                for (const auto& geo : {qwen4, wide, odd, k12, tall}) {
                    const bool old = a8::kquant_f16_weights_supported(g, u, d) && a8::kquant_f16_geometry_supported(geo);
                    const bool now = a8::prompt_envelope_supported(g, u, d, geo);
                    if (now == old) continue;
                    // Only additions, only the Q5_1 triplet, only geometries the Q5_1 body admits.
                    const bool allowed = now && !old && g == 12U && u == 12U && d == 7U &&
                        geo.intermediate <= a8::max_rows && geo.intermediate % 128U == 0U && geo.hidden <= a8::max_hidden;
                    envelope = envelope && allowed;
                    added += allowed ? 1U : 0U;
                }
    // qwen4 and odd (I 384: %128, not %256) are the two admitted geometries; wide (I > 640), K 12 and H 4096 stay out.
    envelope = envelope && added == 2U && a8::prompt_envelope_supported(12U, 12U, 7U, qwen4) &&
        a8::prompt_envelope_supported(12U, 12U, 7U, odd) && !a8::prompt_envelope_supported(12U, 12U, 7U, wide) &&
        !a8::prompt_envelope_supported(12U, 12U, 7U, k12) && !a8::prompt_envelope_supported(12U, 12U, 7U, tall) &&
        !a8::prompt_envelope_supported(13U, 13U, 7U, qwen4) && !a8::prompt_envelope_supported(12U, 12U, 6U, qwen4);
    // Negative control: a predicate that also admitted Q5_K gate/up with Q5_1 down must be caught by the same scan.
    const auto wrong = [&](unsigned g, unsigned u, unsigned d, const a8::Geometry& geo) {
        return a8::prompt_envelope_supported(g, u, d, geo) || (g == 13U && u == 13U && d == 7U);
    };
    const bool control_caught = wrong(13U, 13U, 7U, qwen4) && !a8::prompt_envelope_supported(13U, 13U, 7U, qwen4);
    std::printf("MoE prompt envelope admission (K-quant unchanged, Q4_K+Q5_1 added in %u geometries, control %s): %s\n",
        added, control_caught ? "caught" : "MISSED", envelope && control_caught ? "PASS" : "FAIL");
    const bool ok = formats && envelope && control_caught && mapping_matches() && code_chain() && linear.reads == 1U &&
        xor_slots.reads >= linear.reads;
    std::printf("MoE code/F32 fixture (Q4_K, Q5_K, Q6_K, Q8_0 shared, tail, dropped bias/scale control): %s\n",
        ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
