#include "step_inputs.cuh"
#include "strix/exec/step_lanes.hpp"

namespace strix::cuda::core::step_inputs {
namespace {

template <class View>
__global__ void scatter(const exec::StepBlock* step, View v, unsigned rows) {
    // A rejected draft clears the descriptor, and a captured forward still
    // needs its padding IDs. Other width mismatches have no recovery signal
    // for the forward that consumes this scratch.
    if (!detail::scatter_row(*step, v, threadIdx.x, rows, blockDim.x) && threadIdx.x == 0U) __trap();
}

template <class View>
cudaError_t launch(const exec::StepBlock* step, View v, unsigned rows, cudaStream_t stream) {
    const auto threads = scatter_rows(v, rows);
    if (!step || threads == 0U) return cudaErrorInvalidValue;
    scatter<<<1, threads, 0, stream>>>(step, v, rows);
    return cudaGetLastError();
}

__global__ void scatter_cohort_tokens(const exec::CohortTableRow* table, unsigned rows, std::uint32_t* ids) {
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) ids[row] = (table[row].flags & exec::step_valid) != 0U ? table[row].token : 0U;
}

}  // namespace

cudaError_t enqueue(const exec::StepBlock* step, Linear v, unsigned rows, cudaStream_t stream) { return launch(step, v, rows, stream); }
cudaError_t enqueue(const exec::StepBlock* step, Tree v, unsigned rows, cudaStream_t stream) { return launch(step, v, rows, stream); }
cudaError_t enqueue(const exec::StepBlock* step, FedRow v, unsigned rows, cudaStream_t stream) { return launch(step, v, rows, stream); }
cudaError_t enqueue(const exec::StepBlock* step, FedRows v, unsigned rows, cudaStream_t stream) { return launch(step, v, rows, stream); }
cudaError_t enqueue(const exec::StepBlock* step, Slots v, unsigned rows, cudaStream_t stream) { return launch(step, v, rows, stream); }

cudaError_t enqueue_cohort_tokens(const exec::CohortTableRow* table, unsigned rows,
                                  std::span<std::uint32_t> ids, cudaStream_t stream) {
    if (!table || rows == 0U || rows > ids.size() || rows > exec::kCohortTableMaxRows) return cudaErrorInvalidValue;
    constexpr unsigned threads = 128U;
    scatter_cohort_tokens<<<(rows + threads - 1U) / threads, threads, 0, stream>>>(table, rows, ids.data());
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::step_inputs
