#pragma once

#include "strix/serve/native_control_owner.hpp"

#include <functional>

namespace strix::glm::serve {

// Request ownership only, on the shared native control owner. Physical slots, grouped native work and rank
// control belong to Lead; logical handles never address native state.
class GlmSessionOwner {
public:
    // embed_rows: the native engine takes provided embedding rows, so jobs with virtual ids are admitted.
    GlmSessionOwner(strix::serve::GenerationQueue&, std::uint64_t context, std::uint32_t slots,
                    std::function<void(strix::serve::SessionRuntime&)> turn,
                    std::function<bool()> drained, std::function<bool()> stop,
                    std::function<void()> closing, std::function<void()> stopped,
                    std::function<void()> failed, bool embed_rows = false);
    strix::serve::SessionRuntime& runtime() noexcept { return owner_.runtime(); }
private:
    strix::serve::NativeControlOwner owner_;
};

} // namespace strix::glm::serve
