#pragma once
// The calibrated decode_iu4 pack of a model part (strix-lowbit-calib-pack output, plain or iu4r-h256 coded) lives
// beside the part: the part's path + kDecodeIu4PackSuffix. One convention for every engine that binds decode_iu4
// packs (a tier default admits such a pack only when the model description pins its content identity).
#include <string>
#include <string_view>

namespace strix::lowbit {

inline constexpr std::string_view kDecodeIu4PackSuffix = ".decode-iu4.lowbit-pack";

[[nodiscard]] inline std::string decode_iu4_pack_path(std::string_view part) {
    return std::string(part) + std::string(kDecodeIu4PackSuffix);
}

}  // namespace strix::lowbit
