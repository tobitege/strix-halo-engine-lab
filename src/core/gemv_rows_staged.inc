// Shared small-row GEMV sweep, staged schedule (see gemv_rows.hpp). Textual body: include it inside a
// kernel. A textual include, like the integer main loops, because the same body written
// against callable policies compiled to different register allocation on gfx1151 (spills in
// the sweep, a longer epilogue), and decode sweeps are short enough for that to show.
// In scope at the include:
//   constants  Rows, T, Waves (block = Waves * 32 threads), Buffers (1 or 2), Streams (1 = one matrix, 2 = two matrices sharing every activation read)
//   values     const float* x; unsigned inputs, outputs, first (first of this wave's T outputs), lane;
//              __shared__ float4 staged[Buffers][Rows * 4U * 32U] (x 16-byte aligned, inputs % 16 == 0)
//   macros     GEMV_ROWS_INPUT_ROW(row)                 optional: the activation row staged for `row` (alias of unused rows)
//              GEMV_ROWS_WEIGHT_ROW(stream, output)      a weight row handle (uint8 pointer)
//              GEMV_ROWS_CHUNK                           the type that decodes 16 weights, with at(e)
//              GEMV_ROWS_LOAD_CHUNK(row, start)          a GEMV_ROWS_CHUNK of that row at column `start`
//              GEMV_ROWS_LANE_SUM(partial)               the family's lane sum
//              GEMV_ROWS_STORE(row, output, sum0, sum1)  the family's epilogue (every lane; it stores once
//                                                        and only when output < outputs)
// Every (stream, output, row, lane) accumulator starts at +0 and visits its chunks and their
// elements in ascending order as acc = acc + weight * activation.
// The block stages the next 32 chunks of every row in LDS and its Waves * T outputs share that
// copy: the activations are read once per Waves * T outputs. Two buffers overlap the next stage
// with the products; one buffer halves the LDS at two barriers per step. The pipelined schedule below uses one
// LDS buffer and a register window (Buffers is kept for the binding contract).
{
    static_assert((T == 1U || T == 2U) && (Buffers == 1U || Buffers == 2U) && (Streams == 1U || Streams == 2U));
    const bool valid = first < outputs;
    const auto chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
    // Software pipeline (s_dense2): step s+1's activation window (global -> VGPR) and weight chunks are issued before
    // step s's products and retired only after them, so one window of products hides both latencies. The barriers
    // order LDS only (core::lds_barrier: lgkmcnt, no vmcnt(0) drain), so the prefetch stays in flight across them.
    // LDS slot of chunk c of (row, quarter g) is c ^ (2 g): the 8 lanes of a ds_write_b128 pass hit 8 distinct
    // 16-byte slots (the plain order put them 512 B apart: the measured 19 % bank conflicts); reads stay one
    // permutation of 32 contiguous slots. Loads use clamped in-bounds addresses (no lane guard), so the compiler
    // keeps partial vmcnt waits; out-of-range chunks are staged but never consumed. Products, order and bits unchanged.
    (void)Buffers;
    constexpr unsigned kThreads = Waves * 32U, kSlots = (Rows * 128U + kThreads - 1U) / kThreads;
    const auto last_chunk = chunks - 1U;
    // Plain macros, not lambdas.
    // The fetch and the register hand-over are unconditional (the step clamps to the last one): a conditional fetch
    // turned the arrays into phis.
#ifdef GEMV_ROWS_INPUT_ROW
#define GEMV_ROWS_STAGE_SOURCE(r) std::size_t(GEMV_ROWS_INPUT_ROW(r))
#else
#define GEMV_ROWS_STAGE_SOURCE(r) std::size_t(r)
#endif
// One staged slot per thread per macro use; eight named float4 registers (w0..w7), not an array: an array of them
// stayed a scratch alloca (loop-indexed before unrolling), with a vmcnt wait + scratch round trip per window.
#define GEMV_ROWS_STAGE_FETCH_SLOT(n, fs)                                                                         \
    if constexpr ((n) < kSlots) {                                                                                   \
        const unsigned i = threadIdx.x + (n) * kThreads;                                                            \
        const unsigned r = (i < Rows * 128U ? i : 0U) / 128U, group = i % 128U;                                     \
        const unsigned c = min((fs) * 32U + group / 4U, last_chunk);                                                \
        w##n = *reinterpret_cast<const float4*>(x + GEMV_ROWS_STAGE_SOURCE(r) * inputs + std::size_t(c) * 16U +     \
                                                4U * (group % 4U));                                                 \
    }
#define GEMV_ROWS_STAGE_COMMIT_SLOT(n)                                                                              \
    if constexpr ((n) < kSlots) {                                                                                   \
        const unsigned i = threadIdx.x + (n) * kThreads;                                                            \
        if (Rows * 128U % kThreads == 0U || i < Rows * 128U) {                                                      \
            const unsigned r = i / 128U, group = i % 128U, g = group % 4U;                                          \
            staged[0][(r * 4U + g) * 32U + ((group / 4U) ^ (2U * g))] = w##n;                                       \
        }                                                                                                           \
    }
#define GEMV_ROWS_STAGE_FETCH(wa, wb, fetch_step)                                                                  \
    {                                                                                                               \
        const unsigned fs = (fetch_step);                                                                           \
        GEMV_ROWS_STAGE_FETCH_SLOT(0, fs) GEMV_ROWS_STAGE_FETCH_SLOT(1, fs) GEMV_ROWS_STAGE_FETCH_SLOT(2, fs)       \
        GEMV_ROWS_STAGE_FETCH_SLOT(3, fs) GEMV_ROWS_STAGE_FETCH_SLOT(4, fs) GEMV_ROWS_STAGE_FETCH_SLOT(5, fs)       \
        GEMV_ROWS_STAGE_FETCH_SLOT(6, fs) GEMV_ROWS_STAGE_FETCH_SLOT(7, fs)                                         \
        const auto ws = min(fs * 32U + lane, last_chunk) * 16U;                                                     \
        _Pragma("unroll") for (unsigned t = 0; t < T; ++t) {                                                        \
            wa[t] = GEMV_ROWS_LOAD_CHUNK(wp[t], ws);                                                                \
            if constexpr (Streams == 2U) wb[t] = GEMV_ROWS_LOAD_CHUNK(uptr[t], ws);                                 \
        }                                                                                                           \
    }
#define GEMV_ROWS_STAGE_COMMIT()                                                                                    \
    GEMV_ROWS_STAGE_COMMIT_SLOT(0) GEMV_ROWS_STAGE_COMMIT_SLOT(1) GEMV_ROWS_STAGE_COMMIT_SLOT(2)                    \
    GEMV_ROWS_STAGE_COMMIT_SLOT(3) GEMV_ROWS_STAGE_COMMIT_SLOT(4) GEMV_ROWS_STAGE_COMMIT_SLOT(5)                    \
    GEMV_ROWS_STAGE_COMMIT_SLOT(6) GEMV_ROWS_STAGE_COMMIT_SLOT(7)
    static_assert(kSlots <= 8U, "the staged window has eight register slots per thread");
    float4 w0, w1, w2, w3, w4, w5, w6, w7;
    const std::uint8_t* wp[T];
    const std::uint8_t* uptr[T];
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        // Reuse a valid weight row for unused and tail loads; never store it.
        const auto o = min(first + t, outputs - 1U);
        wp[t] = GEMV_ROWS_WEIGHT_ROW(0U, o);
        uptr[t] = Streams == 2U ? GEMV_ROWS_WEIGHT_ROW(1U, o) : wp[t];
    }
    float acc[T][Rows] = {}, uacc[T][Rows] = {};
    GEMV_ROWS_CHUNK a[T], b[T];
    GEMV_ROWS_STAGE_FETCH(a, b, 0U)
    GEMV_ROWS_STAGE_COMMIT()
    strix::core::lds_barrier();
    for (unsigned step = 0; step < steps; ++step) {
        const bool next = step + 1U < steps;
        GEMV_ROWS_CHUNK na[T], nb[T];
        // The window loads are older in the vmcnt queue than the weight loads, so the commit retires them first.
        GEMV_ROWS_STAGE_FETCH(na, nb, next ? step + 1U : step)
        const unsigned c = step * 32U + lane;
        if (valid && c < chunks) {
            const float4* in = staged[0];
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                // Rows in halves (8 float4 live, not 16: keeps the prefetch window inside 192 VGPR); every (t, r)
                // accumulator still takes e = 4 g + k in ascending order.
                constexpr unsigned kHalf = Rows > 8U ? Rows / 2U : Rows;
#pragma unroll
                for (unsigned h = 0; h < Rows; h += kHalf) {
                    float4 input[kHalf];
#pragma unroll
                    for (unsigned r = 0; r < kHalf; ++r)
                        input[r] = in[((h + r) * 4U + g) * 32U + (lane ^ (2U * g))];
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k) {
                        const unsigned e = 4U * g + k;
#pragma unroll
                        for (unsigned t = 0; t < T; ++t) {
                            const float v = a[t].at(e);
                            float u = 0.0F;
                            if constexpr (Streams == 2U)
                                u = b[t].at(e);
#pragma unroll
                            for (unsigned r = 0; r < kHalf; ++r) {
                                const float value = k == 0   ? input[r].x
                                                    : k == 1 ? input[r].y
                                                    : k == 2 ? input[r].z
                                                             : input[r].w;
                                acc[t][h + r] = acc[t][h + r] + v * value;
                                if constexpr (Streams == 2U)
                                    uacc[t][h + r] = uacc[t][h + r] + u * value;
                            }
                        }
                    }
                }
            }
        }
        if (next) {
            strix::core::lds_barrier();  // every wave has read this window
            GEMV_ROWS_STAGE_COMMIT()
            strix::core::lds_barrier();  // the next window is visible
        }
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            a[t] = na[t];
            if constexpr (Streams == 2U)
                b[t] = nb[t];
        }
    }
#undef GEMV_ROWS_STAGE_FETCH
#undef GEMV_ROWS_STAGE_FETCH_SLOT
#undef GEMV_ROWS_STAGE_COMMIT_SLOT
#undef GEMV_ROWS_STAGE_COMMIT
#undef GEMV_ROWS_STAGE_SOURCE
    if (valid) {
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const float sa = GEMV_ROWS_LANE_SUM(acc[t][r]);
                float sb = 0.0F;
                if constexpr (Streams == 2U)
                    sb = GEMV_ROWS_LANE_SUM(uacc[t][r]);
                GEMV_ROWS_STORE(r, first + t, sa, sb);
            }
        }
    }
}
