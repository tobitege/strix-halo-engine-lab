// Captured one-row binding of the pinned selected-attention score. The graph
// owner supplies a fixed grid and publishes the current position before replay.
__global__ __launch_bounds__(256) void attention_score_graph_pinned_kernel(QsaRowsAttentionViews<1U> views,
    const std::uint16_t* kv, std::uint32_t maximum, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t dim, std::uint32_t slots, GraphSelectionArguments selection) {
    if (!graph_selected_count(selection, views.count[0])) return;
    attention_score_rows_pinned_form<false, 1U, kDraftV2Group, 16U, QsaScoreOrder::lds_tree, false, true>(
        views, kv, maximum, heads, kv_heads, dim, slots, nullptr, blockIdx.x, selection.position.status);
}
