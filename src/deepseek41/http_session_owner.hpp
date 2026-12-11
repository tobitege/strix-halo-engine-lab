#pragma once

#include "strix/serve/native_control_owner.hpp"

#include <functional>

namespace strix::deepseek41 {
// Request-only construction seam on the shared native control owner. The family keeps its finite native control
// turns and physical planner; Runtime owns all taken/pending/active requests.
class HttpSessionOwner {
public:
    HttpSessionOwner(serve::GenerationQueue&, std::uint64_t context, std::uint32_t slots,
                     std::function<void(serve::SessionRuntime&)>, std::function<bool()> drained,
                     std::function<void()> failed, std::function<void()> stopped,
                     bool embed_rows = false, bool sampling = false);
    serve::SessionRuntime& runtime() noexcept { return owner_.runtime(); }
private:
    serve::NativeControlOwner owner_;
};
} // namespace strix::deepseek41
