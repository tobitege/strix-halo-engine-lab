// Shared QSA verify-window group-maxima kernel (STRIX_QSA_WINDOW_SELECT; included inside namespace qsa_flash).
template <unsigned Rows>
__global__ __launch_bounds__(256) void rows_maxima_kernel(QsaRowsSelectViews<Rows> views, std::uint32_t compress_ratio,
    std::uint32_t block_topk, float* maxima, std::uint32_t stride) {
    const auto r = blockIdx.y;
    const auto blocks = views.visible[r] / compress_ratio;
    const auto g = static_cast<std::uint32_t>(blockIdx.x) * 256U + threadIdx.x;
    if (blocks <= block_topk || g >= (blocks + kGroup - 1U) / kGroup) return;
    const float* scores = views.block_scores[r];
    float s[kGroup];
#pragma unroll
    for (unsigned i = 0; i < kGroup; ++i) s[i] = kGroup * g + i < blocks ? scores[kGroup * g + i] : -INFINITY;
    maxima[static_cast<std::uint64_t>(r) * stride + g] = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
}
