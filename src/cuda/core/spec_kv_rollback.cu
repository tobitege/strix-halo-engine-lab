// CUDA body of the device commit by accepted length (spec_kv_rollback.hpp).
#include "spec_kv_rollback.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strix::session {
namespace {

constexpr unsigned kThreads = 256U;

// blockIdx.y < region_count: one region, blocks of x stride its elements. blockIdx.y == region_count, x == 0: the
// lanes' committed lengths (no region reads them, so the two run concurrently).
__global__ __launch_bounds__(kThreads) void spec_kv_commit_kernel(const SpecKvRegion* __restrict__ regions,
                                                                  std::uint32_t region_count,
                                                                  const SpecKvLane* __restrict__ lanes,
                                                                  std::uint32_t lane_count,
                                                                  const std::uint32_t* __restrict__ keeps) {
    if (blockIdx.y == region_count) {
        if (blockIdx.x != 0U) return;
        for (std::uint32_t lane = threadIdx.x; lane < lane_count; lane += kThreads) {
            const auto keep = keeps[lane];
            const auto& l = lanes[lane];
            if (keep > l.window_rows) {
                if (l.status) *l.status = 1U;
            } else if (l.committed) {
                *l.committed += keep;
            }
        }
        return;
    }
    const auto region = regions[blockIdx.y];
    const auto window_rows = lanes[region.lane].window_rows;
    const auto keep = keeps[region.lane];
    const auto n = std::size_t{region.rows} * region.width;
    if (keep >= window_rows) return;
    for (std::size_t i = std::size_t{blockIdx.x} * kThreads + threadIdx.x; i < n; i += std::size_t{gridDim.x} * kThreads) {
        float value{};
        if (spec_kv_select(region, window_rows, keep, i, value)) region.history[i] = value;
    }
}

}  // namespace

void enqueue_spec_kv_commit(const SpecKvRegion* regions, std::uint32_t region_count, const SpecKvLane* lanes,
                            std::uint32_t lane_count, const std::uint32_t* keeps, std::uint32_t max_region_elements,
                            void* stream) {
    if (region_count == 0U && lane_count == 0U) return;
    if (lanes == nullptr || keeps == nullptr || (region_count != 0U && regions == nullptr) || region_count >= 65535U)
        throw std::invalid_argument("spec kv commit: launch arguments");
    const unsigned x = max_region_elements == 0U ? 1U : (max_region_elements + kThreads - 1U) / kThreads;
    spec_kv_commit_kernel<<<dim3(x, region_count + 1U), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        regions, region_count, lanes, lane_count, keeps);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("spec kv commit launch: ") + cudaGetErrorString(e));
}

}  // namespace strix::session
