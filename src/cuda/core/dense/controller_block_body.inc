// Included in dense_mma.cu after mma_dot. Fused low-rank controller tail (dense/controller_block_cuda.hpp). Each
// value is produced by the arithmetic of the launch it replaces:
// - operand norms (residual_mix normalize_pair, BankNorm): lane-strided FMA chain, 256-lane LDS halving tree, BF16-rounded
//   output, kept as the FP32 operand rows [raw | message] (the row layout the down projection reads). rmsnorm_row_regs is
//   the register form of the loop form normalize_pair runs (same chain, same tree, same expressions);
// - down projection (mma3_r1_output_split): the same mma_dot call, eight outputs per block, lo / mid / hi chain, the eight
//   warp partials added in warp order, rounded to BF16 (the latent);
// - gate pair (mma_kernel, K = 64): the same mma_dot call. That CTA gives the whole K to warp 0 (two K32 blocks) and the
//   seven other warps hold +0, so its 8-warp sum is warp 0 accumulator + 0 (one add of +0 equals seven: it turns a -0 into
//   +0). Here every warp is its own 16-output tile and plays warp 0;
// - controller values: core::controller_mix(raw, message, forget, gain), each operation rounded;
// - final norm (norms.cu norm_kernel<rms_bf16>): the same expressions with NREG = 9 (the 16-register incumbent adds +0
//   products of zero padding to a sum that is never -0), block_sum256, BF16 gain, BF16-rounded output.
//
// - readout (Banks form only; mix_cuda_latency.cuh bank_softmax_tiled<true>, the launch launch_mix issues for a
//   normalized two-bank readout of one query): thread (lane = x % 128, bank = x / 128) holds the two strided FMA
//   chains of its bank (virtual lanes lane and lane + 128), their sum enters bank_halving_lane_zero over the bank's
//   128 lanes, the score is scaled by 1 / sqrt(width), thread 0 runs the two-bank softmax, and every message
//   element is fmaf(p1, bank1, fmaf(p0, bank0, 0)). The eight down blocks of a row each compute the row's message
//   (the operand norm reads it from shared memory); block 0 also stores it in the scratch's readout plane, where
//   the gate launch reads it. Block and thread geometry equal the tiled readout's (128 x 2 threads, x-major).
//
// Source policy of both kernels: OneController binds one controller's Args (the incumbent instance); SiteControllers
// binds the independent controllers of one site (the q / k / v layer inputs of a visit, plan::Streams, streams_admit)
// and each z slice of the grid runs the same body on its own Args. No arithmetic depends on blockIdx.z, so every
// stored value of a stream is the value of its own one-controller launch.
struct OneController {
    core::controller_block::Args args;
    __device__ __forceinline__ const core::controller_block::Args& at() const { return args; }
};
struct SiteControllers {
    core::controller_block::Streams site;
    __device__ __forceinline__ const core::controller_block::Args& at() const { return site.args[blockIdx.z]; }
};

template <class Source, bool Banks = false>
__global__ void __launch_bounds__(core::controller_block::kThreads)
controller_output_projection_kernel(const __grid_constant__ Source source) {
    const core::controller_block::Args& a = source.at();
    namespace plan = core::controller_block;
    constexpr unsigned kWidth = kControllerWidth, kIn = 2U * kWidth;
    static_assert(kBf16NarrowOutputs * kControllerDownBlocks == plan::kRank);
    __shared__ __align__(16) float stage[kIn];
    __shared__ float scratch[plan::kThreads];
    __shared__ float partial[8][kBf16NarrowOutputs];
    pdl_trigger();
    const unsigned first = blockIdx.x * kBf16NarrowOutputs;
    const bool upper = (blockIdx.x & 1U) != 0U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
    // The constant weights of this block's eight latents toward L2 before the wait.
    const char* const weight_rows = reinterpret_cast<const char*>(a.down) + std::size_t{first} * kIn * 2U;
    for (unsigned line = threadIdx.x; line < kBf16NarrowOutputs * kIn * 2U / 128U; line += plan::kThreads)
        prefetch_l2(weight_rows + std::size_t{line} * 128U);
    pdl_wait();
    const unsigned row = blockIdx.y;
    const auto offset = std::size_t{row} * kWidth;
    using BankNorm = core::residual_mix::detail::BankNorm;
    if constexpr (Banks) {
        namespace mix = ::strix::cuda::mix::detail;
        static_assert(plan::kThreads == 2U * mix::kPairedLanes && kWidth % mix::kLanes == 0U);
        __shared__ float readout[kWidth];
        __shared__ float probability[2];
        const unsigned bank_lane = threadIdx.x % mix::kPairedLanes, bank = threadIdx.x / mix::kPairedLanes;
        const float* const source = (bank != 0U ? a.bank1 : a.bank0) + offset;
        const float width = static_cast<float>(a.width);
        const float score_scale = 1.0F / sqrtf(width);
        float dot_low = 0.0F, dot_high = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kControllerRegs; ++k) {
            const unsigned i = bank_lane + k * mix::kLanes;
            dot_low = fmaf(a.query[i], source[i], dot_low);
            dot_high = fmaf(a.query[i + mix::kPairedLanes], source[i + mix::kPairedLanes], dot_high);
        }
        const float dot = mix::bank_halving_lane_zero(dot_low + dot_high, bank_lane, scratch + bank * mix::kPairedLanes);
        if (bank_lane == 0U) probability[bank] = dot * score_scale;
        __syncthreads();
        if (threadIdx.x == 0U) {
            float maximum = probability[0];
            maximum = fmaxf(maximum, probability[1]);
            float denominator = 0.0F;
#pragma unroll
            for (unsigned b = 0; b < 2U; ++b) {
                probability[b] = expf(probability[b] - maximum);
                denominator += probability[b];
            }
#pragma unroll
            for (unsigned b = 0; b < 2U; ++b) probability[b] /= denominator;
        }
        __syncthreads();
        float* const published = plan::split_rows(a).message + offset;
#pragma unroll
        for (unsigned k = 0; k < kControllerRegs; ++k) {
            const unsigned i = threadIdx.x + k * plan::kThreads;
            float value = 0.0F;
            value = fmaf(probability[0], a.bank0[offset + i], value);
            value = fmaf(probability[1], a.bank1[offset + i], value);
            readout[i] = value;
            if (blockIdx.x == 0U) published[i] = value;
        }
        __syncthreads();
        // The operand norms of the message form below, the message read from shared memory.
        ops::norm::rmsnorm_row_regs<BankNorm, plan::kThreads, false, kControllerRegs>(scratch, a.raw + offset, nullptr, nullptr, nullptr, true,
            kWidth, a.operand_epsilon, stage, 0, ops::norm::NoStore{});
        __syncthreads();
        ops::norm::rmsnorm_row_regs<BankNorm, plan::kThreads, false, kControllerRegs>(scratch, readout, nullptr, nullptr, nullptr, true,
            kWidth, a.operand_epsilon, stage + kWidth, 0, ops::norm::NoStore{});
    } else {
    ops::norm::rmsnorm_row_regs<BankNorm, plan::kThreads, false, kControllerRegs>(scratch, a.raw + offset, nullptr, nullptr, nullptr, true,
        kWidth, a.operand_epsilon, stage, 0, ops::norm::NoStore{});
    __syncthreads();
    ops::norm::rmsnorm_row_regs<BankNorm, plan::kThreads, false, kControllerRegs>(scratch, a.message + offset, nullptr, nullptr, nullptr, true,
        kWidth, a.operand_epsilon, stage + kWidth, 0, ops::norm::NoStore{});
    }
    __syncthreads();
    const auto state = plan::split_rows(a);
    if (blockIdx.x == 0U && threadIdx.x == 0U) state.ticket[row] = 0U;
    float accumulator[1][4]{};
    mma_dot<WeightFormat::bf16, 1, 3, 4, true>(a.down, kIn, first, stage, 1U, warp, g, qd, accumulator, nullptr, lane, upper);
    if (qd == 0) partial[warp][g] = accumulator[0][upper ? 2 : 0];
    __syncthreads();
    if (threadIdx.x < kBf16NarrowOutputs) {
        const unsigned o = threadIdx.x;
        float value = partial[0][o];
#pragma unroll
        for (int w = 1; w < 8; ++w) value = __fadd_rn(value, partial[w][o]);
        state.latent[std::size_t{row} * plan::kRank + first + o] = attn::group_indexer::bf16_round(value);
    }
}

// Banks: the message is the readout plane of the scratch (stored by block 0 of the row's down launch).
template <class Source, bool Banks = false>
__global__ void __launch_bounds__(core::controller_block::kThreads)
controller_gate_kernel(const __grid_constant__ Source source) {
    const core::controller_block::Args& a = source.at();
    namespace plan = core::controller_block;
    constexpr unsigned kWidth = kControllerWidth, kNreg = kWidth / plan::kThreads;
    static_assert(kWidth % plan::kThreads == 0U && kNreg == kControllerRegs);
    __shared__ float reduction[8];
    __shared__ bool last;
    pdl_trigger();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
    const unsigned o0 = (blockIdx.x * 8U + static_cast<unsigned>(warp)) * kControllerGateTile;
    const char* const forget_rows = reinterpret_cast<const char*>(a.forget) + std::size_t{o0} * plan::kRank * 2U;
    const char* const gain_rows = reinterpret_cast<const char*>(a.gain) + std::size_t{o0} * plan::kRank * 2U;
    if (lane < 16) prefetch_l2(forget_rows + lane * 128);
    else prefetch_l2(gain_rows + (lane - 16) * 128);
    pdl_wait();
    const unsigned row = blockIdx.y;
    const auto offset = std::size_t{row} * kWidth;
    const auto state = plan::split_rows(a);
    const float* const latent = state.latent + std::size_t{row} * plan::kRank;
    float forget[1][4]{}, gain[1][4]{};
    mma_dot<WeightFormat::bf16, 1, 3, 4>(a.forget, plan::kRank, o0, latent, 1U, 0, g, qd, forget, nullptr, lane);
    mma_dot<WeightFormat::bf16, 1, 3, 4>(a.gain, plan::kRank, o0, latent, 1U, 0, g, qd, gain, nullptr, lane);
    float* const controlled = state.controlled + offset;
    if (qd == 0) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned n = o0 + static_cast<unsigned>(g) + 8U * static_cast<unsigned>(half);
            // The 8-warp sum of the other warps' +0 accumulators.
            const float f = __fadd_rn(forget[0][2 * half], 0.0F), c = __fadd_rn(gain[0][2 * half], 0.0F);
            if constexpr (Banks)
                controlled[n] = core::controller_mix(a.raw[offset + n], state.message[offset + n], f, c);
            else
            controlled[n] = core::controller_mix(a.raw[offset + n], a.message[offset + n], f, c);
        }
    }
    // Publish this block's controller values; the last block of the row to take the ticket runs the final norm.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(state.ticket + row, 1U) == gridDim.x - 1U;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float values[kNreg];
    float sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < kNreg; ++i) values[i] = __ldcg(controlled + threadIdx.x + plan::kThreads * i);
#pragma unroll
    for (unsigned i = 0; i < kNreg; ++i) sum = __fadd_rn(sum, __fmul_rn(values[i], values[i]));
    const float squares = block_sum256<false>(sum, reduction);
    const float inverse = STRIX_CUDA_RMS_INVERSE_RN(squares, static_cast<float>(kWidth), a.norm_epsilon);
#pragma unroll
    for (unsigned i = 0; i < kNreg; ++i) {
        const unsigned idx = threadIdx.x + plan::kThreads * i;
        float v = __fmul_rn(values[i], inverse);
        v = __fmul_rn(v, bf16_lo(a.scale[idx]));
        a.output[offset + idx] = __bfloat162float(__float2bfloat16_rn(v));
    }
}
