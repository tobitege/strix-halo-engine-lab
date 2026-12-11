#pragma once

// Geometry of the dense Trellis companion pack, from the description of the model that loads it (no model dimension
// is written here). The pack replaces one input projection per block: the gated query projection of a full-attention
// block (attn_q: hidden -> 2 x n_heads x head_dim, the query carries its output gate) and the output-gate projection
// of a GDN block (attn_gate: hidden -> value_heads x value_head_dim). Block b is full attention when
// (b + 1) % full_attention_interval == 0, as every Qwen hybrid reader (q8_weight_projection_manifest.hpp).
// Host and device usable: no HIP include, no runtime type. hip_dense_trellis_pack.cpp validates and sizes the pack
// from DenseTrellisPackGeometry::of(contract); hip_dense_trellis.hip instantiates its staged activation load for
// kDenseTrellisStagedInputs.

#include <cstdint>

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/projection_role_policy.hpp"

namespace strix {

struct DenseTrellisPackGeometry {
    std::uint64_t hidden = 0, layers = 0, interval = 0;
    std::uint64_t attention_outputs = 0;  // attn_q rows (2 x n_heads x head_dim)
    std::uint64_t gdn_outputs = 0;        // attn_gate rows (value_heads x value_head_dim)
    static constexpr std::uint64_t window_rows = 8U;  // decode scope r1/r2/r4/r8
    static constexpr std::uint64_t splits = 4U;       // split-K partitions of the projection
    static constexpr std::uint64_t max_layers = 64U;  // used-layer witness is one 64-bit mask

    // Any contract with the ModelContract field names (strix/model_contract.hpp).
    template <class Contract> [[nodiscard]] static constexpr DenseTrellisPackGeometry of(const Contract& m) {
        return {m.hidden_size, m.hidden_layers, m.full_attention_interval, 2U * m.attention_heads * m.head_dim,
            m.gdn_value_heads * m.gdn_value_head_dim};
    }
    [[nodiscard]] constexpr bool attention_layer(std::uint64_t layer) const { return (layer + 1U) % interval == 0U; }
    [[nodiscard]] constexpr const char* tensor(std::uint64_t layer) const {
        return attention_layer(layer) ? ".attn_q.weight" : ".attn_gate.weight";
    }
    [[nodiscard]] constexpr std::uint64_t outputs(std::uint64_t layer) const {
        return attention_layer(layer) ? attention_outputs : gdn_outputs;
    }
    [[nodiscard]] constexpr std::uint64_t max_outputs() const {
        return attention_outputs > gdn_outputs ? attention_outputs : gdn_outputs;
    }
    // Trellis tiles, input scales and output scales per replaced tensor.
    [[nodiscard]] constexpr std::uint64_t pack_tensors() const { return 3U * layers; }
    [[nodiscard]] constexpr std::uint64_t transform_bytes() const { return window_rows * hidden * 4U; }
    [[nodiscard]] constexpr std::uint64_t partial_bytes() const { return splits * window_rows * max_outputs() * 4U; }
    // The pack validator: the projection kernel's tile constraints (inputs and outputs multiples of 128) and the
    // used-layer mask. nullptr = admitted.
    [[nodiscard]] constexpr const char* refusal() const {
        if (!hidden || !layers || !interval || !attention_outputs || !gdn_outputs) return "dense trellis model geometry is empty";
        if (hidden % 128U || attention_outputs % 128U || gdn_outputs % 128U)
            return "dense trellis model geometry is not a multiple of 128";
        if (layers > max_layers) return "dense trellis model has more blocks than the used-layer mask";
        return nullptr;
    }
};

// The staged activation load of the projection (hip_dense_trellis.hip core_staged) is compiled for one input width:
// the hidden width of the model the G1 pack is built for (its checkpoint is pinned by load_hip_dense_trellis_pack).
// Any other width runs the generic kernel, which takes the width at runtime.
inline constexpr projection_role::Roles kDenseTrellisG1Roles = STRIX_PROJECTION_ROLES(::strix::model_data::qwen3_8_flash_next);
inline constexpr std::uint32_t kDenseTrellisStagedInputs = kDenseTrellisG1Roles.input_width();
[[nodiscard]] constexpr bool dense_trellis_staged_member(std::uint32_t inputs) { return inputs == kDenseTrellisStagedInputs; }

} // namespace strix
