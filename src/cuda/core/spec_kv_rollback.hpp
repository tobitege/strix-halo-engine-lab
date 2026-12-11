#pragma once

// Device commit by accepted length of a staged speculative window (RowAppendState::commit_staged_device,
// include/strix/session/kv_row_append.hpp). keep is read from device memory; the host never waits for it.
//   - KV: nothing moves. Rows past keep lie beyond the lane's device committed length, which advances by keep;
//     the next window writes at that length and overwrites them.
//   - Convolution histories: each region stores resident_history_value(checkpoint, tape, keep), the element of the
//     synchronous taped commit (advance_histories), for keep < window_rows; keep == window_rows keeps the work's
//     history, as the synchronous commit does. keep > window_rows changes nothing and sets the lane's status to 1.
// The element function is shared with the existing round history repair, so this is the same arithmetic (pure
// copies) and the state is bitwise the synchronous commit's. Backend-neutral: descriptors and the host reference
// here, the CUDA body in spec_kv_rollback.cu.

#include "strix/spec/verify/draft_verify_runner.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SPEC_KV_HD __host__ __device__
#else
#define STRIX_SPEC_KV_HD
#endif

namespace strix::session {

// One (visit, stream) convolution history of one lane; regions come from RowAppendState::visit_resident_history
// with the checkpoint handed to commit_staged_device's enqueue.
struct SpecKvRegion {
    float* history;
    const float* checkpoint;
    const float* tape;
    std::uint32_t rows;   // history rows
    std::uint32_t width;  // stream width
    std::uint32_t lane;   // index into the lanes and keeps arrays
};

struct SpecKvLane {
    std::uint32_t window_rows;  // rows of the staged window (commit_staged_device's window_rows)
    std::uint32_t* committed;   // device committed length (seq_len) of the lane, advanced by keep; may be null
    std::uint32_t* status;      // set to 1 on an invalid keep; may be null
};

// Element `index` of region `region` after the commit with `keep`; returns false when the element is unchanged.
[[nodiscard]] STRIX_SPEC_KV_HD inline bool spec_kv_select(const SpecKvRegion& region, std::uint32_t window_rows,
                                                               std::uint32_t keep, std::size_t index, float& out) noexcept {
    const auto n = std::size_t{region.rows} * region.width;
    if (keep >= window_rows || index >= n) return false;
    out = resident_history_value(region.checkpoint, region.tape, n, region.width, keep, index);
    return true;
}

// Host reference of the device commit (host pointers): the CUDA body runs exactly this per element.
inline void spec_kv_commit_reference(std::span<const SpecKvRegion> regions, std::span<const SpecKvLane> lanes,
                                     const std::uint32_t* keeps) {
    for (const auto& region : regions) {
        const auto keep = keeps[region.lane];
        const auto n = std::size_t{region.rows} * region.width;
        for (std::size_t i = 0; i < n; ++i) {
            float value{};
            if (spec_kv_select(region, lanes[region.lane].window_rows, keep, i, value)) region.history[i] = value;
        }
    }
    for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
        if (keeps[lane] > lanes[lane].window_rows) {
            if (lanes[lane].status) *lanes[lane].status = 1U;
        } else if (lanes[lane].committed) {
            *lanes[lane].committed += keeps[lane];
        }
    }
}

// CUDA: regions and lanes are device arrays (bound once per slot: the addresses do not move between rounds), keeps
// is the device keep array of the round (one entry per lane), stream is a cudaStream_t. One launch, graph-capturable.
// The checkpoint and tape must not alias the history. Nothing is launched for regions == 0 and lanes == 0.
void enqueue_spec_kv_commit(const SpecKvRegion* regions, std::uint32_t region_count, const SpecKvLane* lanes,
                            std::uint32_t lane_count, const std::uint32_t* keeps, std::uint32_t max_region_elements,
                            void* stream);

}  // namespace strix::session
