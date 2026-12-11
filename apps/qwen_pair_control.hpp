#pragma once
// The Qwen pair control link as the host-only deployment binding (qwen_deploy.inc) sees it: startup admission and
// refusal exchange on the host transport before any device route exists. The device link
// (qwen_pair_transport.hpp) defines it from the engine's transport setting; a host inspection test that includes
// the binding without the device route defines its own (opening a live link there is a failure).
#include "strix/dist/transport.hpp"
#include <memory>

namespace strix::qwen_pp {
inline std::unique_ptr<dist::Transport> open_pair_control(unsigned rank);
} // namespace strix::qwen_pp
