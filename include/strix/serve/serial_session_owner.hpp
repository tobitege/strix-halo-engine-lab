#pragma once

#include "strix/serve/native_control_engine.hpp"

namespace strix::serve {

// Adapts one synchronous native request to the common owner. Logical leases
// carry generations only: no slot number ever addresses native model state.
class SerialSessionOwner {
public:
    SerialSessionOwner(GenerationQueue&, GenerationEngine&,
        std::function<void(const GenerationStats&)> observe = {});
    SessionRuntime& runtime() noexcept { return runtime_; }

private:
    SessionHooks owner_hooks(std::function<void(const GenerationStats&)>);
    void turn(SessionRuntime&);
    GenerationEngine& native_;
    NativeControlEngine engine_;
    session::KvStore leases_;
    SessionRuntime runtime_;
};

} // namespace strix::serve
