// Launch the same kernel specializations in the runtime and standalone fixtures.
template <unsigned Rows>
void launch_score_single(QsaRowsScoreViews<Rows> scores, unsigned cta_rows, bool split_loads,
    const void* keys, bool packed, unsigned blocks, unsigned index_dim, float* maxima,
    unsigned maxima_stride, const uint2* ranges, hipStream_t stream) {
    constexpr unsigned W = kScoreWaves;
    const auto score = [&]<unsigned R, bool S, bool Packed>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(score_kernel<Rows, R, W, false, false, true, 1U, false, Packed, S>),
            dim3(((blocks + 31U) / 32U + W - 1U) / W, Rows / R), dim3(W * 32U), 0, stream,
            scores, keys, blocks, index_dim, maxima, maxima_stride, ranges);
    };
    const auto launch = [&]<unsigned R>() {
        if (split_loads) {
            if (packed) score.template operator()<R, true, true>();
            else score.template operator()<R, true, false>();
        } else {
            if (packed) score.template operator()<R, false, true>();
            else score.template operator()<R, false, false>();
        }
    };
    if constexpr (Rows == 64U) {
        if (cta_rows == 64U) { launch.template operator()<64U>(); return; }
        if (cta_rows == 32U) { launch.template operator()<32U>(); return; }
    }
    launch.template operator()<kScoreRows>();
}
