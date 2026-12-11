#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace strix::spec::dflash {

enum class LayerLinear : std::size_t { q, k, v, o, gate, up, down };

inline constexpr std::array<std::string_view, 7> kLayerLinearNames{
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};

[[nodiscard]] inline std::string layer_linear_name(unsigned layer, LayerLinear role) {
    return "layers." + std::to_string(layer) + "." + std::string(kLayerLinearNames[static_cast<std::size_t>(role)]);
}

}  // namespace strix::spec::dflash
