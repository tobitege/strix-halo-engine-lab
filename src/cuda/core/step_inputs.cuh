#pragma once

#include "core/step_inputs_plan.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <span>

namespace strix::exec { struct CohortTableRow; }

namespace strix::cuda::core::step_inputs {

// The caller supplies the launch width (including explicit padding) and orders
// descriptor/sidecar producers and consumers on the stream. A zero-row device
// descriptor clears the launched projection. Other width mismatches leave
// scratch untouched and fail asynchronously.
cudaError_t enqueue(const exec::StepBlock* step, Linear v, unsigned rows, cudaStream_t stream);
cudaError_t enqueue(const exec::StepBlock* step, Tree v, unsigned rows, cudaStream_t stream);
cudaError_t enqueue(const exec::StepBlock* step, FedRow v, unsigned rows, cudaStream_t stream);
cudaError_t enqueue(const exec::StepBlock* step, FedRows v, unsigned rows, cudaStream_t stream);
cudaError_t enqueue(const exec::StepBlock* step, Slots v, unsigned rows, cudaStream_t stream);
cudaError_t enqueue_cohort_tokens(const exec::CohortTableRow* table, unsigned rows,
                                  std::span<std::uint32_t> ids, cudaStream_t stream);

}  // namespace strix::cuda::core::step_inputs
#endif
