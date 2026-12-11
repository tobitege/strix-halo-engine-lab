// Shared core: the Q8_0-injection hyper-connection projection kernels (fused and batched staged forms). Textual
// fragment included inside the launcher's namespace; the including file provides kStagedThreads, kStagedOutputs,
// kStagedPitch, typed_projection_role and typed_batched_projection_role. Launchers only bind and launch.
// Q8_0 injection (Qwen4 packs): the injection role runs the typed Q8_0 decode of the down role. The generic staged
// kernel decodes the same Q8_0 block (load_linear_weight kind 8 == typed_projection_weight<8>), so the bits are the
// generic path's. Bindings of the shared role templates above; the F32-injection kernels are unchanged.
__global__ void typed_fused_hyper_projection_q8_inject_kernel(
    const float* normalized, const void* down, std::uint32_t width,
    std::uint32_t streams, std::uint32_t lowrank, float* low,
    const void* inject, float* injection_output, std::uint32_t lowrank_blocks) {
    __shared__ float values[kStagedThreads];
    __shared__ float coefficients[kStagedOutputs][kStagedPitch];
    if (blockIdx.x < lowrank_blocks)
        typed_projection_role<8U, false>(normalized, down, width, streams, lowrank,
            blockIdx.x, low, values, coefficients);
    else
        typed_projection_role<8U, true>(normalized, inject, width, streams, streams,
            blockIdx.x - lowrank_blocks, injection_output, values, coefficients);
}

__global__ void batched_typed_hyper_projection_q8_inject_kernel(
    const float* normalized, const void* down, std::uint32_t width,
    std::uint32_t streams, std::uint32_t lowrank, float* low,
    const void* inject, float* injection_output, std::uint32_t lowrank_blocks) {
    __shared__ float values[kStagedThreads];
    __shared__ float coefficients[kStagedOutputs][kStagedPitch];
    if (blockIdx.x < lowrank_blocks) {
        const auto rows_left = lowrank - blockIdx.x * kStagedOutputs;
        if (rows_left >= kStagedOutputs)
            typed_batched_projection_role<8U, false, true>(normalized, down, width, streams, lowrank,
                blockIdx.x, low, values, coefficients);
        else
            typed_batched_projection_role<8U, false, false>(normalized, down, width, streams, lowrank,
                blockIdx.x, low, values, coefficients);
    } else {
        const auto role_block = blockIdx.x - lowrank_blocks;
        const auto rows_left = streams - role_block * kStagedOutputs;
        if (rows_left >= kStagedOutputs)
            typed_batched_projection_role<8U, true, true>(normalized, inject, width, streams, streams,
                role_block, injection_output, values, coefficients);
        else
            typed_batched_projection_role<8U, true, false>(normalized, inject, width, streams, streams,
                role_block, injection_output, values, coefficients);
    }
}
