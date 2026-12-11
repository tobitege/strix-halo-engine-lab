#pragma once

#include <hip/hip_runtime.h>

#include "decode_qkv_post.hpp"
#include "ops/norm/rms_bf16_rows.hpp"

namespace strix::attn_core::decode_qkv_post {
namespace detail {

template <class Traits>
__device__ __forceinline__ void finish_head(const Args& args, const Plane& plane, unsigned head,
                                            float* scratch, std::uint16_t* cache) {
    float* row = plane.data + std::size_t{head} * plane.width;
    if (plane.norm_width != 0U) {
        ops::norm::rmsnorm_row<Traits, kLanes, false, ops::norm::NoStore, kNormRegs>(
            scratch, row, nullptr, nullptr, plane.gain, {}, plane.norm_width, args.epsilon, row, 0U,
            ops::norm::NoStore{});
        __syncthreads();  // Pairs and cache reads can cross lanes of the norm.
    }
    const auto table_offset = std::size_t{*args.position} * args.rotary_pairs;
    for (unsigned pair = threadIdx.x; pair < plane.width / 2U; pair += kLanes) {
        finish_pair(plane, pair, args.rotary_pairs, args.cos + table_offset, args.sin + table_offset,
                    row, cache);
    }
}

template <class QueryNorm, class KvNorm>
__global__ __launch_bounds__(kLanes) void kernel(Args args) {
    __shared__ float scratch[kLanes];
    const unsigned block = blockIdx.x;
    if (block < args.query.heads)
        finish_head<QueryNorm>(args, args.query, block, scratch, nullptr);
    else
        finish_head<KvNorm>(args, args.key_value, block - args.query.heads, scratch, args.cache_row);
}

}  // namespace detail

// All writable head images and the cache row must be disjoint. The norm's
// gains and the rotary tables are read-only and must not alias those images.
template <class QueryNorm, class KvNorm>
hipError_t enqueue(const Args& args, hipStream_t stream) {
    if (!fits(args)) return hipErrorInvalidValue;
    detail::kernel<QueryNorm, KvNorm><<<args.query.heads + args.key_value.heads, kLanes, 0, stream>>>(args);
    return hipGetLastError();
}

}  // namespace strix::attn_core::decode_qkv_post
