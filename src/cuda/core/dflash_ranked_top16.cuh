#pragma once

#include "resident_tail.cuh"
#include "spec/dflash/dflash_rows.hpp"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_runtime.h>

namespace strix::cuda::core::dflash_top16 {

using ::strix::spec::dflash::row_ops::TopChunks;
namespace rows = ::strix::spec::dflash::row_ops;
inline constexpr unsigned threads = 64U;
inline constexpr unsigned items_per_thread = 4U;
inline constexpr unsigned keep = 16U;
inline constexpr unsigned tile_capacity = threads * items_per_thread;

[[nodiscard]] inline constexpr unsigned chunk_items(unsigned vocab) {
    return vocab == 0U ? 0U : (vocab - 1U) / rows::kTopChunks + 1U;
}

[[nodiscard]] inline constexpr bool admits(unsigned count, const TopChunks& args) {
    return count != 0U && count <= 65535U && args.k == keep &&
        chunk_items(args.vocab) != 0U && chunk_items(args.vocab) <= tile_capacity;
}

namespace detail {

template <unsigned Items, bool Resident>
__global__ void ranked_chunks(TopChunks a, unsigned items) {
    using Sort = ::cub::BlockRadixSort<std::uint64_t, threads, Items>;
    __shared__ typename Sort::TempStorage scratch;
    const auto row = std::size_t{blockIdx.y};
    const auto* logits = a.logits + row * a.vocab;
    const unsigned begin = blockIdx.x * items;
    std::uint64_t key[items_per_thread]{};
    bool bad = false;
    if constexpr (Resident) ::strix::cuda_core::resident_tail::enter();

#pragma unroll
    for (unsigned j = 0; j < items_per_thread; ++j) {
        const unsigned offset = j * threads + threadIdx.x;
        const unsigned id = begin + offset;
        if (offset >= items || id >= a.vocab) continue;
        key[j] = rows::rank_key(logits[id], id);
        bad |= key[j] == 0U;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0U) atomicOr(a.failure, 1U);
    Sort(scratch).SortDescending(key);

    // Blocked order puts the first 16 entries in the first four threads.
    const auto base = (row * rows::kTopChunks + blockIdx.x) * keep;
#pragma unroll
    for (unsigned j = 0; j < items_per_thread; ++j) {
        const unsigned position = threadIdx.x * items_per_thread + j;
        if (position >= keep) break;
        a.values[base + position] = rows::rank_value(key[j], logits);
        a.ids[base + position] = rows::rank_id(key[j]);
    }
}

}  // namespace detail

inline cudaError_t enqueue(unsigned count, const TopChunks& args, cudaStream_t stream) {
    if (!admits(count, args) || !args.logits || !args.values || !args.ids || !args.failure) return cudaErrorInvalidValue;
    const dim3 grid(rows::kTopChunks, count), block(threads);
    const unsigned items = chunk_items(args.vocab);
    if (serve::resident_tail_overlap_enabled())
        return ::strix::cuda_core::resident_tail::launch(detail::ranked_chunks<items_per_thread, true>,
            grid, block, stream, args, items);
    detail::ranked_chunks<items_per_thread, false><<<grid, block, 0, stream>>>(args, items);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::dflash_top16
