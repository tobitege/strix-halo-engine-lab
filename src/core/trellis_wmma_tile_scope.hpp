#pragma once

#if defined(__GNUC__) || (defined(__clang__) && !defined(_MSC_VER))
#define STRIX_TRELLIS_WMMA_WEAK __attribute__((weak))
#define STRIX_TRELLIS_WMMA_HAS_WEAK 1
#else
#define STRIX_TRELLIS_WMMA_WEAK
#define STRIX_TRELLIS_WMMA_HAS_WEAK 0
#endif

#if STRIX_TRELLIS_WMMA_HAS_WEAK || defined(STRIX_TRELLIS_WMMA_TILE_LINKED)
#define STRIX_TRELLIS_WMMA_HAS_HOOKS 1
#else
#define STRIX_TRELLIS_WMMA_HAS_HOOKS 0
#endif

// Optional extension to the linked Trellis archive. Both functions are in
// the same object as its WMMA launcher, which the ordinary GEMM path pulls in.
extern "C" int strix_trellis_set_wmma_tile(int config) noexcept STRIX_TRELLIS_WMMA_WEAK;
extern "C" int strix_trellis_last_wmma_tile() noexcept STRIX_TRELLIS_WMMA_WEAK;

namespace strix::core::trellis_tile {

inline bool wmma_override_available() noexcept {
#if STRIX_TRELLIS_WMMA_HAS_WEAK
    return strix_trellis_set_wmma_tile && strix_trellis_last_wmma_tile;
#else
    // A caller on this toolchain must explicitly link both hooks.
    return STRIX_TRELLIS_WMMA_HAS_HOOKS != 0;
#endif
}

class WmmaTileScope {
public:
    explicit WmmaTileScope(int config) noexcept : active_(config >= 0 && wmma_override_available()) {
#if STRIX_TRELLIS_WMMA_HAS_HOOKS
        if (active_) saved_ = strix_trellis_set_wmma_tile(config);
#endif
    }
    ~WmmaTileScope() {
#if STRIX_TRELLIS_WMMA_HAS_HOOKS
        if (active_) (void)strix_trellis_set_wmma_tile(saved_);
#endif
    }
    WmmaTileScope(const WmmaTileScope&) = delete;
    WmmaTileScope& operator=(const WmmaTileScope&) = delete;
    [[nodiscard]] int applied() const noexcept {
#if STRIX_TRELLIS_WMMA_HAS_HOOKS
        return active_ ? strix_trellis_last_wmma_tile() : -1;
#else
        return -1;
#endif
    }
private:
    bool active_;
    int saved_ = -1;
};

} // namespace strix::core::trellis_tile

#undef STRIX_TRELLIS_WMMA_HAS_WEAK
#undef STRIX_TRELLIS_WMMA_WEAK
#undef STRIX_TRELLIS_WMMA_HAS_HOOKS
