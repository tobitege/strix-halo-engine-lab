#pragma once
// Load-time H32 IQ4_NL images of the routed experts (TURBO lever prompt_moe_h32; builder: the backend's residency,
// rule: strix/moe/h32_repack.hpp). Keyed by the resident addresses of the stored gate / up / down tensors, like the W4A4
// images: the prompt MoE of a layer with an image runs the shared H32 FP16 WMMA kernels on it; the stored tensors stay
// the source of decode and of every layer without an image. Backend-neutral: the owners free device memory.
#include "strix/model_manifest.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/moe/h32.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::moe_core::h32 {

struct ImageLayer {
    std::uint32_t gate = 0, up = 0, down = 0;  // manifest tensor indices
    unsigned hidden = 0, intermediate = 0, experts = 0;
};
// Layers whose three routed tensors are local rank-3 [K, N, E] matrices of a format with a reference dequant (and not
// already H32), K and N multiples of 32. Pure manifest inspection.
[[nodiscard]] inline std::vector<ImageLayer> image_layers(const ModelManifest& manifest) {
    constexpr std::string_view gate_name = ".ffn_gate_exps.weight";
    const auto find = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < manifest.tensors.size(); ++i)
            if (manifest.tensors[i].name == name) return static_cast<int>(i);
        return -1;
    };
    const auto matrix = [](const ManifestTensor& t, std::uint64_t k, std::uint64_t n, std::uint64_t e) {
        if (t.placement.kind != PlacementKind::local || t.dimensions.size() != 3U || t.dimensions[0] != k ||
            t.dimensions[1] != n || t.dimensions[2] != e || t.ggml_type == gguf_type || !ggml_dequant::supported(t.ggml_type))
            return false;
        const auto g = ggml_dequant::geometry(t.ggml_type);
        return g && k % g->block_elements == 0U && t.byte_size == e * n * (k / g->block_elements) * g->block_bytes;
    };
    std::vector<ImageLayer> out;
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& gate = manifest.tensors[i];
        if (!gate.name.ends_with(gate_name) || gate.dimensions.size() != 3U) continue;
        const std::string prefix = gate.name.substr(0, gate.name.size() - gate_name.size());
        const int up = find(prefix + ".ffn_up_exps.weight"), down = find(prefix + ".ffn_down_exps.weight");
        if (up < 0 || down < 0) continue;
        const std::uint64_t h = gate.dimensions[0], inter = gate.dimensions[1], e = gate.dimensions[2];
        if (h == 0U || inter == 0U || e == 0U || h > 65536U || inter > 65536U || e > 65536U || h % width || inter % width) continue;
        if (!matrix(gate, h, inter, e) || !matrix(manifest.tensors[static_cast<std::size_t>(up)], h, inter, e) ||
            !matrix(manifest.tensors[static_cast<std::size_t>(down)], inter, h, e))
            continue;
        out.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(up), static_cast<std::uint32_t>(down),
                       static_cast<unsigned>(h), static_cast<unsigned>(inter), static_cast<unsigned>(e)});
    }
    return out;
}
// Device bytes of the images of `layers` (gate, up: E x N rows of K = hidden; down: E x hidden rows of K = intermediate).
[[nodiscard]] inline std::uint64_t image_bytes(const std::vector<ImageLayer>& layers) {
    std::uint64_t bytes = 0;
    for (const auto& l : layers)
        bytes += std::uint64_t{l.experts} * (2U * std::uint64_t{l.intermediate} * (l.hidden / width) +
                                              std::uint64_t{l.hidden} * (l.intermediate / width)) * block_bytes;
    return bytes;
}

struct ImageModel {
    struct Layer {
        std::uintptr_t gate{}, up{}, down{};  // resident addresses of the stored tensors (the key)
        const std::uint8_t* image[3]{};       // device H32 images: gate, up, down
        unsigned experts = 0, hidden = 0, intermediate = 0;
    };
    std::vector<Layer> layers;
    std::vector<std::shared_ptr<void>> owners;
    std::uint64_t bytes = 0;
    double seconds = 0.0;
    [[nodiscard]] const Layer* find(std::uintptr_t gate, std::uintptr_t up, std::uintptr_t down, unsigned experts,
                                    unsigned hidden, unsigned intermediate) const noexcept {
        for (const auto& l : layers)
            if (l.gate == gate && l.up == up && l.down == down && l.experts == experts && l.hidden == hidden &&
                l.intermediate == intermediate)
                return &l;
        return nullptr;
    }
};

}  // namespace strix::moe_core::h32
