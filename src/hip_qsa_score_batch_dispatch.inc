inline void launch_score_batch(const ScoreGroup<64U>* descriptors, const void* keys, bool packed,
    const uint2* ranges, unsigned index_dim, unsigned max_blocks, unsigned cta_rows,
    bool split_loads, unsigned count, hipStream_t stream) {
    constexpr unsigned W = qsa_flash::kScoreWaves;
    const auto score = [&]<unsigned R, bool S>() {
        if (packed)
            hipLaunchKernelGGL(HIP_KERNEL_NAME(qsa_flash::score_kernel<64U, R, W, false, false, true, 1U, true, true, S>),
                dim3(((max_blocks + 31U) / 32U + W - 1U) / W, 64U / R, count), dim3(W * 32U), 0, stream,
                QsaRowsScoreViews<64U>{}, keys, 0U, index_dim, nullptr, 0U,
                ranges, nullptr, descriptors);
        else
            hipLaunchKernelGGL(HIP_KERNEL_NAME(qsa_flash::score_kernel<64U, R, W, false, false, true, 1U, true, false, S>),
                dim3(((max_blocks + 31U) / 32U + W - 1U) / W, 64U / R, count), dim3(W * 32U), 0, stream,
                QsaRowsScoreViews<64U>{}, keys, 0U, index_dim, nullptr, 0U,
                ranges, nullptr, descriptors);
    };
    const auto rows = [&]<bool S>() {
        switch (cta_rows) {
        case 32U: score.template operator()<32U, S>(); break;
        case 64U: score.template operator()<64U, S>(); break;
        default: score.template operator()<qsa_flash::kScoreRows, S>(); break;
        }
    };
    if (split_loads) rows.template operator()<true>();
    else rows.template operator()<false>();
}
