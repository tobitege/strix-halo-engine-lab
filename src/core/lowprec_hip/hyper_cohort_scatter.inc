// Shared decode cohort scatter kernel for HC WMMA staging (included in the caller's anonymous namespace).
struct HyperCohortScatter { void* output[32]; float* injection[32]; };
template <typename Word>
__global__ __launch_bounds__(256) void hyper_cohort_scatter_kernel(HyperCohortScatter to, const void* output,
    std::uint64_t output_stride, const float* injection, std::uint64_t injection_stride, std::uint32_t first,
    std::uint32_t hidden, std::uint32_t streams) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x);
    const auto* from = reinterpret_cast<const Word*>(static_cast<const unsigned char*>(output) +
        static_cast<std::uint64_t>(first + row) * output_stride);
    auto* out = static_cast<Word*>(to.output[row]);
    for (std::uint32_t i = threadIdx.x; i < hidden; i += 256U) out[i] = from[i];
    if (injection && threadIdx.x < streams) {
        const auto* values = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const unsigned char*>(injection) +
            static_cast<std::uint64_t>(first + row) * injection_stride);
        reinterpret_cast<std::uint32_t*>(to.injection[row])[threadIdx.x] = values[threadIdx.x];
    }
}
