#include "glm/serve/glm_session_owner.hpp"

namespace strix::glm::serve {
namespace {
strix::serve::SessionHooks control_hooks(
    std::function<void(strix::serve::SessionRuntime&)> turn, std::function<bool()> drained,
    std::function<bool()> stop, std::function<void()> closing,
    std::function<void()> stopped, std::function<void()> failed) {
    strix::serve::SessionHooks h;
    h.control_turn = std::move(turn); h.native_drained = std::move(drained);
    h.stop_requested = std::move(stop); h.closing = std::move(closing);
    h.stopped = std::move(stopped); h.failed = std::move(failed);
    return h;
}
}

GlmSessionOwner::GlmSessionOwner(strix::serve::GenerationQueue& queue, std::uint64_t context,
    std::uint32_t slots, std::function<void(strix::serve::SessionRuntime&)> turn,
    std::function<bool()> drained, std::function<bool()> stop, std::function<void()> closing,
    std::function<void()> stopped, std::function<void()> failed, bool embed_rows)
    : owner_(queue, context, slots, {"GLM", embed_rows, false},
             control_hooks(std::move(turn), std::move(drained), std::move(stop), std::move(closing),
                           std::move(stopped), std::move(failed))) {}

} // namespace strix::glm::serve
