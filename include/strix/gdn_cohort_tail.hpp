#pragma once
#include <cstdint>
#include <span>
// Cohort GDN window tail: when the recurrence of every session and the gated RMS norm of its rows run as one segments
// launch (blockIdx.y = session) instead of the segments recurrence followed by one norm launch over all cohort rows.
// Backend-neutral admission; the HIP body is the window tail of src/hip_gdn_launcher.hip (one 512-lane block per value
// head: sixteen 8-column recurrence waves, a block barrier, then the 128-leaf norm of each row).
//
// Exactness: each session runs the same per-head body as the single-window tail (STRIX_QPERSIST_GDN_TAIL), whose
// recurrence keeps the tile/leaf arithmetic and stores of the 8-column segments recurrence and whose norm keeps the
// tree, rounding and expressions of the norm launch. Only the session index comes from blockIdx.y, so every row keeps
// its bits; the launch count per GDN layer drops by one.
namespace strix::gdn {
// The whole-head block holds sixteen waves of eight value columns (head_dim 128).
inline constexpr std::uint32_t kCohortTailColumns = 8U;
inline constexpr std::uint32_t kCohortTailHeadDim = 128U;
// Bit n of admitted_sizes: the single-window tail admits n-row windows (qpersist_gdn_row_span_tail_admitted(n)).
[[nodiscard]] constexpr std::uint32_t cohort_tail_size_bit(std::uint32_t rows) noexcept {
    return rows < 32U ? 1U << rows : 0U;
}
struct CohortTailQuery {
    bool enabled = true;              // STRIX_GDN_COHORT_TAIL: unset = on, "0" = separate recurrence and norm launches
    bool segments_launch = false;     // part 2 of every session runs as one segments launch (prepare + recurrence)
    bool dense_a8 = false;            // dense A8: the norm launch also quantizes the out projection's rows
    std::uint32_t columns = kCohortTailColumns;  // STRIX_GDN_ROW_SPAN_COLUMNS of the segments recurrence
    std::uint32_t head_dim = 0;       // key == value head dim of the model
    std::uint32_t admitted_sizes = 0; // window tail admission by row count (cohort_tail_size_bit)
    std::span<const std::uint32_t> session_rows{};  // rows of each session in the cohort
};
[[nodiscard]] constexpr bool cohort_tail(const CohortTailQuery& query) noexcept {
    if (!query.enabled || !query.segments_launch || query.dense_a8 || query.columns != kCohortTailColumns ||
        query.head_dim != kCohortTailHeadDim || query.session_rows.empty())
        return false;
    // One launch runs one size (the register allocation of that size's window tail): every session has the first
    // session's row count.
    const auto rows = query.session_rows.front();
    if (rows != 2U && rows != 4U && rows != 8U) return false;  // the body's established 2/4/8-row forms
    if ((query.admitted_sizes & cohort_tail_size_bit(rows)) == 0U) return false;
    for (const auto other : query.session_rows)
        if (other != rows) return false;
    return true;
}
}  // namespace strix::gdn
