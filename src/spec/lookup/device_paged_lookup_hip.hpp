#pragma once
// HIP kernels of the paged-history trigram lookup (contract and statements: strix/spec/lookup/device_paged_lookup.hpp).
// The kernels call the shared statements (append_committed, evaluate, better, copy), so a device slot's index image and
// a device proposal are the host Slot's byte for byte.
//
// Device images, all indexed by slot:
//   tokens        token arena (pages of 1,024 tokens)
//   page_tables   [slots][table_stride] arena page of each 1,024 positions; the host maps pages before a launch
//   mapped_pages  [slots] valid entries of the slot's page table; an append stops at the first unmapped position
//   indexes       [slots][4 << sets_log2] index image (sets_log2 of the arena: sets_log2_for(slot token capacity))
//   sizes         [slots] committed tokens
// A query is safe for any index image (the shared evaluate bounds every position), so the images need no clearing for
// safety; a slot that is opened or restored still gets a zeroed or uploaded image so that its sources are its own.
// A launch names its lanes by slot (lane_slot[lanes]; distinct slots). Appends of one slot are sequential in one thread:
// the set order of the index is the order of the positions.
#include <hip/hip_runtime.h>

#include "strix/spec/lookup/device_paged_lookup.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::lookup::paged::hip {

struct DeviceSlots {
    std::uint32_t* tokens = nullptr;
    const std::uint32_t* page_tables = nullptr;
    const std::uint32_t* mapped_pages = nullptr;
    std::uint32_t* indexes = nullptr;
    std::uint32_t* sizes = nullptr;
    std::uint32_t table_stride = kHistoryMaxPages;
    std::uint32_t sets_log2 = kMinSetsLog2;

    __device__ __forceinline__ HistoryView view(std::uint32_t slot) const {
        return {tokens, page_tables + std::size_t{slot} * table_stride, sizes[slot]};
    }
    __device__ __forceinline__ std::uint32_t* index(std::uint32_t slot) const {
        return indexes + std::size_t{slot} * index_entries(sets_log2);
    }
};

struct AppendArgs {
    DeviceSlots slots;
    const std::uint32_t* lane_slot = nullptr;  // [lanes]
    const std::uint32_t* tokens = nullptr;     // [lanes][stride] committed tokens of this round, in order
    const std::uint32_t* counts = nullptr;     // [lanes]
    std::uint32_t stride = 0;
};
struct QueryArgs {
    DeviceSlots slots;
    const std::uint32_t* lane_slot = nullptr;  // [lanes]
    const std::uint32_t* pending = nullptr;    // [lanes]
    const std::uint32_t* room = nullptr;       // [lanes] rows the lane can verify
    Proposal* proposals = nullptr;             // [lanes]
    std::uint32_t lanes = 0;
};

inline constexpr unsigned kQueryThreads = 32U;
static_assert(kCandidates <= kQueryThreads);

// grid (lanes), block 1: one thread commits its lane's tokens in order.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void append_kernel(AppendArgs a) {
    if (threadIdx.x != 0U) return;
    const std::uint32_t lane = blockIdx.x, slot = a.lane_slot[lane];
    const std::uint32_t* table = a.slots.page_tables + std::size_t{slot} * a.slots.table_stride;
    const std::uint32_t mapped = a.slots.mapped_pages[slot] < a.slots.table_stride ? a.slots.mapped_pages[slot]
                                                                                  : a.slots.table_stride;
    a.slots.sizes[slot] = append_committed(a.slots.tokens, table, mapped, a.slots.index(slot), a.slots.sets_log2,
        a.slots.sizes[slot], a.tokens + std::size_t{lane} * a.stride, a.counts[lane]);
}

// grid (lanes), block 32: threads 0 .. 15 evaluate one (probe, way) candidate each; thread 0 reduces them in
// (probe, way) order and writes the proposal.
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void query_kernel(QueryArgs a) {
    __shared__ std::uint32_t lengths[kCandidates];
    __shared__ std::uint32_t ends[kCandidates];
    const std::uint32_t lane = blockIdx.x, slot = a.lane_slot[lane];
    const HistoryView history = a.slots.view(slot);
    const std::uint32_t pending = a.pending[lane];
    if (threadIdx.x < kCandidates) {
        const Candidate candidate = evaluate(a.slots.index(slot), a.slots.sets_log2, history, pending, threadIdx.x / kWays,
            threadIdx.x % kWays);
        lengths[threadIdx.x] = candidate.length;
        ends[threadIdx.x] = candidate.end;
    }
    __syncthreads();
    if (threadIdx.x != 0U) return;
    Candidate best;
    for (std::uint32_t c = 0; c < kCandidates; ++c) {
        const Candidate candidate{lengths[c], ends[c]};
        if (better(candidate, best)) best = candidate;
    }
    const std::uint32_t cap = copy_cap(a.lanes);
    copy(history, pending, best, a.room[lane] < cap ? a.room[lane] : cap, a.proposals[lane]);
}

inline hipError_t enqueue_append(const AppendArgs& a, std::uint32_t lanes, hipStream_t stream) {
    if (lanes == 0U) return hipSuccess;
    if (!valid_sets_log2(a.slots.sets_log2)) return hipErrorInvalidValue;
    append_kernel<1U><<<lanes, 1, 0, stream>>>(a);
    return hipGetLastError();
}
inline hipError_t enqueue_query(const QueryArgs& a, hipStream_t stream) {
    if (a.lanes == 0U) return hipSuccess;
    if (a.lanes > kMaxLanes || !valid_sets_log2(a.slots.sets_log2)) return hipErrorInvalidValue;
    query_kernel<kQueryThreads><<<a.lanes, kQueryThreads, 0, stream>>>(a);
    return hipGetLastError();
}

}  // namespace strix::lookup::paged::hip
