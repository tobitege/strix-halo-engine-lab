#pragma once

#include "strix/env_flags.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace strix::core {

// Copy fold of a residual-block walk (STRIX_SERVE_COPY_FOLD, default on): a committed block image, a saved loop
// entry and its restores are the bytes of an image that the walk only reads afterwards, so they take that image by
// reference instead of a device copy. The walk then draws the next writable hidden image from a fixed set of arena
// images; an image returns to the set when its last reference (block slot, loop entry, hidden) is dropped. The same
// bytes are read by the same kernels, so the fold is bitwise to the copying walk. Resolved once per process so eager
// execution and graph capture select the same schedule.
// Host fixtures compare both walks in one process: -1 follows the switch, 0 / 1 force it.
inline int& copy_fold_fixture_override() {
    static int forced = -1;
    return forced;
}

inline bool copy_fold_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_COPY_FOLD", true, EnvFlagMatch::exact);
    const int forced = copy_fold_fixture_override();
    return forced < 0 ? enabled : forced != 0;
}

// Reference counts over N arena images (index-based; the caller owns the image views).
template <std::size_t N>
class ResidualImagePool {
public:
    static constexpr unsigned none = static_cast<unsigned>(N);

    // Image `index` starts held once (the walk's initial hidden image).
    unsigned hold(unsigned index) {
        if (index >= N) throw std::out_of_range("residual image pool: bad image");
        ++refs_[index];
        return index;
    }

    // A free image, held once.
    unsigned acquire() {
        for (unsigned i = 0; i < N; ++i)
            if (refs_[i] == 0U) return hold(i);
        throw std::logic_error("residual image pool: no free image");
    }

    void release(unsigned index) {
        if (index == none) return;
        if (index >= N || refs_[index] == 0U) throw std::logic_error("residual image pool: release of a free image");
        --refs_[index];
    }

    [[nodiscard]] unsigned references(unsigned index) const { return index < N ? refs_[index] : 0U; }

private:
    std::array<unsigned, N> refs_{};
};

}  // namespace strix::core
