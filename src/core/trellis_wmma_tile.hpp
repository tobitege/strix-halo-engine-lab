#pragma once

#include <cstddef>

namespace strix::core::trellis_tile {

// Host submission state shared by the library selector, its launch receipt,
// and CPU tests. A kernel captures its geometry in the launch arguments.
struct WmmaTileOverride {
    int requested = -1;
    int applied = -1;

    int set(int config) noexcept {
        const int previous = requested;
        requested = config;
        applied = -1;
        return previous;
    }

    template<class Config, std::size_t N>
    [[nodiscard]] int compatible(int rows, int columns, const Config (&configs)[N]) const noexcept {
        if (rows <= 8 || columns <= 0 || requested < 0 || static_cast<std::size_t>(requested) >= N) return -1;
        return columns % configs[requested].bn == 0 ? requested : -1;
    }
};

inline thread_local WmmaTileOverride wmma_tile_override;

} // namespace strix::core::trellis_tile
