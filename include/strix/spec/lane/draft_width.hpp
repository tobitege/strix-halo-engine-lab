#pragma once

#include <utility>

namespace strix::spec {

// The serving owner supplies the live width for a synchronous chain draft.
// A caller outside that scope has no served-width qualification.
class ChainDraftWidthScope {
public:
    explicit ChainDraftWidthScope(unsigned lanes) noexcept : previous_(std::exchange(live_lanes_, lanes)) {}
    ~ChainDraftWidthScope() { live_lanes_ = previous_; }
    ChainDraftWidthScope(const ChainDraftWidthScope&) = delete;
    ChainDraftWidthScope& operator=(const ChainDraftWidthScope&) = delete;

    [[nodiscard]] static unsigned live_lanes() noexcept { return live_lanes_; }

private:
    static inline thread_local unsigned live_lanes_ = 0U;
    unsigned previous_;
};

}  // namespace strix::spec
