#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_TOPK_HD __host__ __device__ __forceinline__
#else
#define STRIX_TOPK_HD inline
#endif

namespace strix::ops::topk {

// Count candidates with a larger key, breaking ties by the smaller ID.
template <class Id>
STRIX_TOPK_HD unsigned descending_key_rank(const std::uint32_t* keys, unsigned count, unsigned i, Id id_at) {
    const auto key = keys[i], id = id_at(i);
    unsigned rank = 0;
    for (unsigned j = 0; j < count; ++j) {
        const auto other = keys[j], other_id = id_at(j);
        rank += other > key || (other == key && other_id < id);
    }
    return rank;
}

struct IndexId {
    STRIX_TOPK_HD unsigned operator()(unsigned i) const { return i; }
};

}  // namespace strix::ops::topk

#undef STRIX_TOPK_HD
