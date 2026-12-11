#include "deepseek41/http_session_owner.hpp"

namespace strix::deepseek41 {
namespace {
serve::SessionHooks control_hooks(std::function<void(serve::SessionRuntime&)> turn, std::function<bool()> drained,
                                  std::function<void()> failed, std::function<void()> stopped) {
    serve::SessionHooks h;
    h.control_turn = std::move(turn); h.native_drained = std::move(drained); h.failed = std::move(failed);
    h.stopped = std::move(stopped);
    return h;
}
}
HttpSessionOwner::HttpSessionOwner(serve::GenerationQueue& q, std::uint64_t context, std::uint32_t slots,
                                   std::function<void(serve::SessionRuntime&)> turn,
                                   std::function<bool()> drained, std::function<void()> failed,
                                   std::function<void()> stopped, bool embed_rows, bool sampling)
    : owner_(q, context, slots, {"DS41", embed_rows, sampling},
             control_hooks(std::move(turn), std::move(drained), std::move(failed), std::move(stopped))) {}
} // namespace strix::deepseek41
