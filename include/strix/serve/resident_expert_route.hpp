#pragma once

#include "strix/serve/resident_append_kind.hpp"

namespace strix::serve {

// Both descriptor images stay resident until all programs that reference them
// are destroyed. A prompt always builds its state from the checkpoint image.
class ResidentExpertRoute {
public:
    explicit ResidentExpertRoute(bool available = false) noexcept : available_(available) {}

    bool select(bool candidate) noexcept {
        candidate = available_ && candidate;
        if (alternate_ == candidate) return false;
        alternate_ = candidate;
        return true;
    }

    [[nodiscard]] bool alternate(ResidentAppendKind kind) const noexcept {
        return alternate_ && kind != ResidentAppendKind::prefill;
    }

private:
    bool available_ = false, alternate_ = false;
};

}  // namespace strix::serve
