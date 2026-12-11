// Norm epilogue of the row-grid read + norm (mix_cuda_read_norm.cuh), after mix_body.inc in a 256-thread block whose
// row is blockIdx.x: one text for the transition kernel and for a kernel that runs it as a phase.
    // One block per row (grid = rows): the body above ran its row loop once, for row blockIdx.x, and ended with a
    // block barrier, so this block's raw stores are visible to all of its threads.
    __shared__ float red[8];
    const std::size_t base = std::size_t{blockIdx.x} * args.width;
    const unsigned n = args.width;
    for (unsigned q = 0; q < args.query_count; ++q) {
        const residual::TransitionNorm& epilogue = transition.norm[q];
        if (epilogue.output == nullptr) continue;  // uniform over the block
        const float* xp = args.output[q] + base;
        float xr[kReadNormRegs];
        float gr[kReadNormRegs];
        float p = 0.0F;
#pragma unroll
        for (unsigned i = 0; i < kReadNormRegs; ++i) {
            const unsigned idx = threadIdx.x + kLanes * i;
            xr[i] = idx < n ? xp[idx] : 0.0F;
            gr[i] = (epilogue.gain != nullptr && idx < n) ? ::strix::cuda_core::bf16_lo(epilogue.gain[idx]) : 1.0F;
        }
#pragma unroll
        for (unsigned i = 0; i < kReadNormRegs; ++i) p = __fadd_rn(p, __fmul_rn(xr[i], xr[i]));
        const float ss = ::strix::cuda_core::block_sum256(p, red);
        const float inv = STRIX_CUDA_RMS_INVERSE_RN(ss, static_cast<float>(n), transition.norm_epsilon);
        float* yp = epilogue.output + base;
#pragma unroll
        for (unsigned i = 0; i < kReadNormRegs; ++i) {
            const unsigned idx = threadIdx.x + kLanes * i;
            if (idx < n) {
                float v = __fmul_rn(xr[i], inv);
                if (epilogue.gain != nullptr) v = __fmul_rn(v, gr[i]);
                yp[idx] = __bfloat162float(__float2bfloat16_rn(v));
            }
        }
    }
