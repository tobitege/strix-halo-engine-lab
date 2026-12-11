#pragma once

#include <atomic>
#include <cstddef>

#if defined(__CUDACC__)
#define STRIX_VISIT_BARRIER_HD __host__ __device__
#else
#define STRIX_VISIT_BARRIER_HD
#endif

namespace strix::cuda::core::visit_barrier {

// Grid barrier of a persistent visit kernel (exec::plan_persistent_visits: one kernel per layer visit, its cut groups
// as phases). Phase p + 1 of any block starts only after every block of the grid finished phase p and its stores are
// visible, which is the ordering a launch boundary gives the split chain; each phase runs the same inline bodies, so
// the stored bits are unchanged. One zeroed word per barrier.
//
// Precondition (checked on the host with `resident` before the kernel is chosen): every block of the grid is resident
// at once. A block that could only start after another one ends would never arrive and the kernel would not finish.
// Every block crosses every barrier (no early return), and the words are zeroed before each launch, a graph replay
// included: a stale count would let a block pass without waiting.
struct Words {
    unsigned* arrived;  // [barrier], zero before the launch
    unsigned blocks;    // blocks of the grid
};

[[nodiscard]] constexpr std::size_t word_count(unsigned barriers) noexcept { return barriers; }

// All `blocks` run together when the device holds that many blocks of this kernel at once.
[[nodiscard]] constexpr bool resident(unsigned blocks, unsigned processors, unsigned blocks_per_processor) noexcept {
    return blocks != 0U && processors != 0U && blocks_per_processor != 0U &&
           blocks <= static_cast<unsigned long long>(processors) * blocks_per_processor;
}

// Process-wide owner of the barrier kernels: the words of the one stream that may launch them. Residency is checked
// per kernel, not against other resident work, so two barrier kernels of different streams must never co-run; the
// first words to claim keep the right until released (the owning backend's destruction), every other caller is
// refused and keeps its separate launches. Launches of the owner are ordered on its own stream.
inline std::atomic<const void*>& owner() noexcept {
    static std::atomic<const void*> words{nullptr};
    return words;
}
[[nodiscard]] inline bool claim(const void* words) noexcept {
    if (!words) return false;
    const void* expected = nullptr;
    return owner().compare_exchange_strong(expected, words) || expected == words;
}
inline void release(const void* words) noexcept {
    const void* expected = words;
    if (words) (void)owner().compare_exchange_strong(expected, nullptr);
}

#if defined(__CUDACC__)
// Called by every thread of every block, with the same barrier index in the same order.
__device__ __forceinline__ void cross(const Words& words, unsigned index) {
    __syncthreads();
    if (threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U) {
        __threadfence();  // this block's phase stores are visible to the grid before it reports
        atomicAdd(words.arrived + index, 1U);
        const volatile unsigned* const arrived = words.arrived + index;
        while (*arrived < words.blocks) {
        }
        __threadfence();
    }
    __syncthreads();
}
#endif

// Self-clearing, epoch-tagged barriers of a kernel a graph may replay. Each barrier owns two 64-bit device words,
// `arrived` and `passed`, each holding (epoch << 32 | count). A block counts itself with a compare-and-swap that
// restarts the count at one whenever the word's tag is not the launch's epoch, so whatever an earlier launch left
// there (a partial count of a launch that did not finish, any old value) is never counted: no launch can pass a
// barrier on another launch's arrivals. `passed` counts the blocks that left the barrier and the last one zeroes both
// words, so a graph replay (same epoch: the argument is frozen at capture) finds them clean without a clearing node:
// a block leaves only after every block arrived and counts itself only after it left, so when the count is complete
// no block still reads `arrived`.
//
// Epochs: next_epoch() per launch call (never 0, the tag of cleared words). An eager launch therefore never shares
// its epoch with any earlier launch. A captured launch keeps the epoch of its capture for every replay; a replay that
// stopped inside a barrier could leave a partial count under that same epoch, which only happens when the kernel
// itself faulted (a launch that fails to start touches no word), and a faulted kernel leaves the context unusable.
// The host still zeroes the words before the next launch after any failed stage it sees (belt and braces).
// Same residency precondition as above; and the device must not run two barrier kernels of different streams at once
// (each could hold blocks the other waits for): claim() above.
inline constexpr unsigned kClearingWordsPerBarrier = 2U;  // 64-bit words
[[nodiscard]] constexpr std::size_t clearing_bytes(unsigned barriers) noexcept {
    return std::size_t{barriers} * kClearingWordsPerBarrier * sizeof(unsigned long long);
}
[[nodiscard]] inline unsigned next_epoch() noexcept {
    static std::atomic<unsigned> epoch{0U};
    unsigned value = epoch.fetch_add(1U, std::memory_order_relaxed) + 1U;
    while (value == 0U) value = epoch.fetch_add(1U, std::memory_order_relaxed) + 1U;
    return value;
}
// The tagged count a word holds after `count` blocks of launch `epoch` counted themselves on it.
[[nodiscard]] STRIX_VISIT_BARRIER_HD constexpr unsigned long long tagged(unsigned epoch, unsigned count) noexcept {
    return (static_cast<unsigned long long>(epoch) << 32U) | count;
}
// One counting step (the device's compare-and-swap computes exactly this from the word it read): continue this
// epoch's count, or restart it at one over anything else.
[[nodiscard]] STRIX_VISIT_BARRIER_HD constexpr unsigned long long counted(unsigned long long word, unsigned epoch) noexcept {
    return static_cast<unsigned>(word >> 32U) == epoch ? word + 1U : tagged(epoch, 1U);
}

struct ClearingWords {
    unsigned long long* words;  // [barrier][arrived, passed], 8-byte aligned, zero before the first launch
    unsigned blocks;
    unsigned epoch;  // next_epoch() of this launch call; never 0
};

#if defined(__CUDACC__)
namespace detail {
__device__ __forceinline__ unsigned long long count_in(unsigned long long* word, unsigned epoch) {
    unsigned long long seen = *static_cast<const volatile unsigned long long*>(word);
    for (;;) {
        const unsigned long long next = counted(seen, epoch);
        const unsigned long long found = atomicCAS(word, seen, next);
        if (found == seen) return next;
        seen = found;
    }
}
}  // namespace detail

// Called by every thread of every block, with the same barrier index in the same order.
__device__ __forceinline__ void cross(const ClearingWords& words, unsigned index = 0U) {
    __syncthreads();
    if (threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U) {
        unsigned long long* const arrived = words.words + std::size_t{index} * kClearingWordsPerBarrier;
        unsigned long long* const passed = arrived + 1;
        __threadfence();  // this block's phase stores are visible to the grid before it reports
        (void)detail::count_in(arrived, words.epoch);
        const unsigned long long complete = tagged(words.epoch, words.blocks);
        const volatile unsigned long long* const watch = arrived;
        while (*watch != complete) {
        }
        __threadfence();
        if (detail::count_in(passed, words.epoch) == complete) {
            *passed = 0ULL;
            *arrived = 0ULL;
            __threadfence();
        }
    }
    __syncthreads();
}
#endif

}  // namespace strix::cuda::core::visit_barrier
