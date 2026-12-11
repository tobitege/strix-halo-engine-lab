#pragma once

#include "attn_core/head_shape_members.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KEY_WALK_HD __host__ __device__
#else
#define STRIX_KEY_WALK_HD
#endif

namespace strix::attn_core {

inline constexpr unsigned kLongKeyWalkContext = 16U * 1024U;
inline constexpr unsigned kLongKeyWalkStep = 4U;

// The lookahead walk is admitted for the compiled members of head_members::LongKeyWalk (model descriptors).
constexpr bool long_key_walk(bool enabled, unsigned dim, unsigned visible) {
    return enabled && head_members::LongKeyWalk::contains_dim(dim) && visible >= kLongKeyWalkContext;
}

// Leave the last key for the iteration that does not issue a lookahead load.
STRIX_KEY_WALK_HD constexpr unsigned key_walk_body(unsigned first, unsigned end) {
    return first < end ? end - first - 1U : 0U;
}
STRIX_KEY_WALK_HD constexpr unsigned key_walk_full_end(unsigned first, unsigned end) {
    const unsigned count = key_walk_body(first, end);
    return first + count - count % kLongKeyWalkStep;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// The caller preloads key first. Consume<true> issues the next key while it
// evaluates the current one. The final call only scores the already-loaded key.
template <class Consume>
__device__ __forceinline__ void walk_prefetched_keys(unsigned first, unsigned end, const Consume& consume) {
    const unsigned full = key_walk_full_end(first, end);
    unsigned key = first;
#pragma unroll 1
    for (; key < full; key += kLongKeyWalkStep) {
#pragma unroll
        for (unsigned i = 0; i < kLongKeyWalkStep; ++i) consume.template operator()<true>(key + i);
    }
#pragma unroll 1
    for (; key + 1U < end; ++key) consume.template operator()<true>(key);
    consume.template operator()<false>(key);
}
#endif

} // namespace strix::attn_core

#undef STRIX_KEY_WALK_HD
