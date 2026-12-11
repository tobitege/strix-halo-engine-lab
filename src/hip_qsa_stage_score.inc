#if !defined(STRIX_QSA_SPLIT_SCORE_TUS)
namespace qsa_flash {
#include "hip_qsa_score_batch_dispatch.inc"
}
#endif

// Shared by the real stage batch/split and the standalone device byte fixture.
// All grid geometry and template choices come from the original call maximum.
void qpf2k_stage_score_launch(const qsa_flash::ScoreGroup<64U>* descriptors,
    const void* keys, bool packed, const uint2* ranges, std::uint32_t index_dim,
    std::uint32_t max_blocks, std::uint32_t first, std::uint32_t count, hipStream_t stream, bool allow_band = true) {
    if (allow_band && qsa_flash::index_band()) {
        qsa_flash::launch_index_band<64U, true>(QsaRowsScoreViews<64U>{}, keys, packed, max_blocks,
            index_dim, nullptr, 0U, descriptors + first, count, stream);
        return;
    }
    const unsigned cta_rows = qsa_flash::score_rows(max_blocks);
    const bool split_loads = qsa_flash::score_split_loads();
#if defined(STRIX_QSA_SPLIT_SCORE_TUS)
    qsa_score_launch::batch(descriptors + first, keys, packed, ranges, index_dim, max_blocks,
        cta_rows, split_loads, count, stream);
#else
    qsa_flash::launch_score_batch(descriptors + first, keys, packed, ranges, index_dim, max_blocks,
        cta_rows, split_loads, count, stream);
#endif
}
