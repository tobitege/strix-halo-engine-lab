#pragma once

#include "strix/gguf_reader.hpp"

#include <cstdint>
#include <stdexcept>

namespace strix::qwen35 {

// onfly converts BF16 weights at load. converted reads the already packed
// tiles. Automatic selection follows the GGUF's Strix pack marker.
enum class TurboWeights : std::uint8_t { off, native, onfly, converted, automatic };

[[nodiscard]] inline TurboWeights resolve_file_weights(TurboWeights requested, const gguf::FileInfo& info) {
    if (requested == TurboWeights::automatic)
        return info.strix_nvfp4_tile_pack ? TurboWeights::converted : TurboWeights::off;
    if (info.strix_nvfp4_tile_pack && requested != TurboWeights::converted)
        throw std::invalid_argument("qwen35: converted NVFP4 pack requires the converted weight source (--turbo-weights converted)");
    if (!info.strix_nvfp4_tile_pack && requested == TurboWeights::converted)
        throw std::invalid_argument("qwen35: converted weight source requires a Strix NVFP4 pack with its global-scale table");
    return requested;
}

}  // namespace strix::qwen35
