#pragma once
// Launches of the fused low-rank controller tail on tensor cores (plan and admission: controller_block_cuda_plan.hpp).
#include "controller_block_cuda_plan.hpp"
#include "strix/cuda_core/dense.hpp"

namespace strix::cuda_core {

// Both forms of Args: `message` given (controller_block_admits), or the two banks and the query
// (controller_block_banks_admits: launch 1 computes the readout and stores it for launch 2; no readout launch).
// Launch 1: BF16-rounded operand norms of the raw row and the message, then the down projection; zeroes the row's ticket.
[[nodiscard]] cudaError_t controller_block_down(const core::controller_block::Args& args, cudaStream_t stream);
// Launch 2: gate pair, controller values and (last block of the row to take the ticket) the final norm into args.output.
[[nodiscard]] cudaError_t controller_block_gate(const core::controller_block::Args& args, cudaStream_t stream);
// The same two launches for the controllers of one site (grid z = stream, controller_block_site_admits): each stream
// stores the values of its own two launches above.
[[nodiscard]] cudaError_t controller_block_down(const core::controller_block::Streams& site, cudaStream_t stream);
[[nodiscard]] cudaError_t controller_block_gate(const core::controller_block::Streams& site, cudaStream_t stream);

// Wide candidate for a precomputed readout. Its Split-K and RMS order follow the resident BF16 row.
[[nodiscard]] cudaError_t enqueue_controller_block_wide(const core::controller_block::Args& args,
                                                       cudaStream_t stream);

// Eager entry for the same two leaves used by the recorded program.
[[nodiscard]] inline cudaError_t enqueue_controller_block(const core::controller_block::Args& args,
                                                          cudaStream_t stream, bool wide = false) {
    if (wide) return enqueue_controller_block_wide(args, stream);
    const auto status = controller_block_down(args, stream);
    if (status != cudaSuccess) return status;
    return controller_block_gate(args, stream);
}

}  // namespace strix::cuda_core
