#include "inkling2_mini_forward_backend.hpp"

namespace strix::inkling2 {

#include "inkling2_mini_forward_packed_moe.inc"

template <class Tail>
void MiniForwardBackend::moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail)
#include "inkling2_mini_forward_moe_with.inc"

void MiniForwardBackend::moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output)
#include "inkling2_mini_forward_moe.inc"

}  // namespace strix::inkling2
