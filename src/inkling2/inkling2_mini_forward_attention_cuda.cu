#include "inkling2_mini_forward_backend.hpp"

namespace strix::inkling2 {

#include "inkling2_mini_forward_attention_adapter.inc"

void MiniForwardBackend::attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output)
#include "inkling2_mini_forward_attention_grouped.inc"

}  // namespace strix::inkling2
