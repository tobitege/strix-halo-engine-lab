#pragma once

namespace strix::core {

// Switch the cache policy on an aligned immutable weight read.
template <class T>
__device__ __forceinline__ T streaming_weight_load(const T* p, bool streaming) {
#if defined(__HIPCC__)
    if (!streaming) return *p;
    // Keep LLVM from merging the two loads and discarding the temporal hint.
    asm volatile("" ::: "memory");
    const T value = __builtin_nontemporal_load(p);
    asm volatile("" ::: "memory");
    return value;
#else
    return streaming ? __ldcs(p) : *p;
#endif
}

}  // namespace strix::core
