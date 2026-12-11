#pragma once

#include "strix/env_flags.hpp"

namespace strix::attn_core {

struct CausalPrefillTile {
    unsigned row_block;
    unsigned head;
};

// Grid x runs fastest. All heads of a given query block see the same
// number of keys. Number their CTAs together, from the longest prefix to
// the shortest. Each CTA still traverses keys in its original order.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr CausalPrefillTile longest_first_tile(unsigned job, unsigned blocks, unsigned heads) noexcept {
    return {blocks - 1U - job / heads, job % heads};
}

inline bool longest_first_prefill() {
    static const bool enabled = envcfg::flag("STRIX_PREFILL_LONGEST_FIRST", false, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::attn_core
