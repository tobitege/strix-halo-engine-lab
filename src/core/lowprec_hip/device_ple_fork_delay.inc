// Shared diagnostic delay kernel for device PLE fork-join tests.
__global__ void device_ple_fork_delay_kernel(std::uint32_t iterations) {
    if (blockIdx.x || threadIdx.x) return;
    volatile std::uint32_t spin = iterations;
    for (std::uint32_t i = 0; i < iterations; ++i) spin = spin * 1664525U + 1013904223U;
}
