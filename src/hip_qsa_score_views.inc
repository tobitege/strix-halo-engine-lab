template <unsigned Rows> struct QsaRowsScoreViews {
    const float* index_query[Rows];
    float* block_scores[Rows];
    std::uint32_t blocks[Rows]; // 0 when the row selects all visible tokens
    const std::uint32_t* halt = nullptr; // draft-step stage gate (one-row MTP pool score), nullptr = ungated
};
