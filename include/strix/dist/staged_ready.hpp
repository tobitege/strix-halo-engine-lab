#pragma once
#include <cstddef>
#include <cstdint>

namespace strix::dist {
// Two dedicated coherent cache lines, never overlaid with a payload or its trailer.
// CPU prepares ready/done before exposing a view; the last GPU block resets its
// cacheable counter before publishing done (no memset/event per exchange).
// `done` is stored by the device (system-scope release) while the CPU spins on it, and cleared by the CPU when it
// prepares the next view; `ready` is stored by the CPU and loaded by the device. On one line each store took the line from the other side's reader; each has its own.
struct alignas(64) StagedReady {
    alignas(64) std::uint64_t done = 0;
    alignas(64) std::uint64_t ready = 0;
    unsigned* block_counter = nullptr; // GPU-cacheable scratch; reset by the last block, never by CPU in the hot path
};
static_assert(sizeof(StagedReady) == 128);
static_assert(offsetof(StagedReady, done) == 0 && offsetof(StagedReady, ready) == 64 && offsetof(StagedReady, block_counter) == 72);
struct ProducerStage {
    void* data = nullptr;
    StagedReady* flag = nullptr; // device alias, not a CPU pointer to be dereferenced by callers
    std::uint64_t token = 0;
    unsigned* counter = nullptr; // == flag->block_counter (device memory), for the lean helpers below
};
struct ConsumerStage {
    const void* data = nullptr;
    StagedReady* flag = nullptr;
    std::uint64_t token = 0;
    unsigned* counter = nullptr;
};

}
