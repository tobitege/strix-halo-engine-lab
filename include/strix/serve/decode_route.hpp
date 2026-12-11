#pragma once

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::serve {

enum class DecodeRoute : std::uint8_t { native, cohort, automatic };

[[nodiscard]] constexpr std::string_view decode_route_name(DecodeRoute route) noexcept {
    switch (route) {
    case DecodeRoute::native: return "native";
    case DecodeRoute::cohort: return "cohort";
    case DecodeRoute::automatic: return "auto";
    }
    return {};
}

[[nodiscard]] inline DecodeRoute parse_decode_route(std::string_view name) {
    if (name == decode_route_name(DecodeRoute::automatic)) return DecodeRoute::automatic;
    if (name == decode_route_name(DecodeRoute::native)) return DecodeRoute::native;
    if (name == decode_route_name(DecodeRoute::cohort)) return DecodeRoute::cohort;
    throw std::invalid_argument("--serve-route requires auto|native|cohort");
}

// Automatic dispatch runs inside the cohort owner so changing load never moves a live request's state.
[[nodiscard]] constexpr DecodeRoute resolve_decode_route(DecodeRoute requested, std::uint32_t live) noexcept {
    if (requested != DecodeRoute::automatic) return requested;
    return live == 1U ? DecodeRoute::native : DecodeRoute::cohort;
}

} // namespace strix::serve
