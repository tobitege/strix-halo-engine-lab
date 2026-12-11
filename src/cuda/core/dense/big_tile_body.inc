// Common staged MMA and ordered K fold for the dense tiles.
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int swz = swz_mask<BKB>(g);  // (row & 3) == (g & 3) for every row this thread reads
    static_assert(OutWarps == 1 || OutWarps == 2);
    const int wm = warp & (OutWarps - 1), wn = warp >> (OutWarps - 1);
    float S[MT][NT][4], acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) S[i][j][k] = acc[i][j][k] = 0.0f;

    const std::uint32_t nkb = a.nkb;
#ifdef STRIX_DENSE_BIG_DIRECT_INPUT
    core::tall::Bf16WarpK k_order{nkb};
#endif
    std::uint32_t nload = 0;
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; ++s) {
#ifdef STRIX_DENSE_BIG_DIRECT_INPUT
        if (nload < nkb)
            load_unit<T, NT, BKB, MT, OutWarps, true>(a, smem + s * C::STAGE_ELEMS,
                                                    o0, r0, k_order.pop(), call.input);
#else
        if (nload < nkb) load_unit<T, NT, BKB, MT, OutWarps>(a, smem + s * C::STAGE_ELEMS, o0, r0, a.kbs[nload]);
#endif
        ++nload;
        cp_commit();
    }
    std::uint32_t n = 0;
    std::uint32_t seg_begin = 0;
    for (std::uint32_t seg = 0; seg < a.nseg; ++seg) {
#ifdef STRIX_DENSE_BIG_DIRECT_INPUT
        const std::uint32_t seg_stop = k_order.end(seg);
#else
        const std::uint32_t seg_stop = a.seg_end[seg];
#endif
        for (; n < seg_stop; ++n) {
            cp_wait<C::STAGES - 2>();
            __syncthreads();
#ifdef STRIX_DENSE_BIG_DIRECT_INPUT
            if (nload < nkb)
                load_unit<T, NT, BKB, MT, OutWarps, true>(a, smem + (nload % C::STAGES) * C::STAGE_ELEMS,
                                                        o0, r0, k_order.pop(), call.input);
#else
            if (nload < nkb) load_unit<T, NT, BKB, MT, OutWarps>(a, smem + (nload % C::STAGES) * C::STAGE_ELEMS, o0, r0, a.kbs[nload]);
#endif
            ++nload;
            cp_commit();
            const std::uint16_t* sA = smem + (n % C::STAGES) * C::STAGE_ELEMS;
            const std::uint16_t* sB = sA + C::A_ELEMS;
#pragma unroll
            for (int blk = 0; blk < BKB; ++blk) {
            float scl[MT][2];
            [[maybe_unused]] float part[MT][NT][4];
            if constexpr (MODE == kFold) {
                const std::uint32_t kb = a.kbs[n] + blk;
                const std::uint32_t nb = a.in >> 5;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const std::uint32_t orow = min(o0 + wm * (16 * MT) + mt * 16 + h * 8 + g, a.out - 1);
                        scl[mt][h] = __ldg(a.scales + static_cast<std::size_t>(orow) * nb + kb);
                    }
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k) part[i][j][k] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int pu = (blk * 8 + 2 * q + s) ^ swz;
                uint2 af[MT][2];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        af[mt][h] = *reinterpret_cast<const uint2*>(sA + (wm * (16 * MT) + mt * 16 + h * 8 + g) * C::UK + pu * 4);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint2 bf[T];
#pragma unroll
                    for (int t = 0; t < T; ++t)
                        bf[t] = *reinterpret_cast<const uint2*>(sB + (t * C::BN + wn * NT * 8 + nt * 8 + g) * C::UK + pu * 4);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const std::uint32_t av[4] = {af[mt][0].x, af[mt][1].x, af[mt][0].y, af[mt][1].y};
#pragma unroll
                        for (int t = T - 1; t >= 0; --t) {
                            if constexpr (MODE == kFold) mma<F16>(part[mt][nt], av, bf[t].x, bf[t].y);
                            else mma<F16>(acc[mt][nt], av, bf[t].x, bf[t].y);
                        }
                    }
                }
            }
            if constexpr (MODE == kFold) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        acc[mt][nt][0] = __fadd_rn(acc[mt][nt][0], __fmul_rn(scl[mt][0], part[mt][nt][0]));
                        acc[mt][nt][1] = __fadd_rn(acc[mt][nt][1], __fmul_rn(scl[mt][0], part[mt][nt][1]));
                        acc[mt][nt][2] = __fadd_rn(acc[mt][nt][2], __fmul_rn(scl[mt][1], part[mt][nt][2]));
                        acc[mt][nt][3] = __fadd_rn(acc[mt][nt][3], __fmul_rn(scl[mt][1], part[mt][nt][3]));
                    }
            }
            }  // blk
        }
        // segment end: S = S + acc (the first segment initialises S), acc = 0
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    S[i][j][k] = seg == 0 ? acc[i][j][k] : __fadd_rn(S[i][j][k], acc[i][j][k]);
                    acc[i][j][k] = 0.0f;
                }
        seg_begin = seg_stop;
    }
    (void)seg_begin;
    cp_wait<0>();
    // epilogue: c0,c1 = (out g, rows 2q, 2q+1), c2,c3 = (out g + 8, ...)
    big_epilogue<NT, RoundBf16, MT>(a, o0, r0, wm, wn, g, q, [&](int mt, int nt, int k, int) {
        float v = S[mt][nt][k];
        if constexpr (MODE == kSplit) v = __fmul_rn(v, a.gscale);
        return v;
    });
