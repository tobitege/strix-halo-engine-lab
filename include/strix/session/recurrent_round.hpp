#pragma once

#include "strix/session/ring_plan.hpp"

#include <cstdint>

namespace strix::session {

enum class RecurrentCommitSource { base, final, checkpoint, operands };

struct RecurrentCommit {
    RecurrentCommitSource source;
    std::uint32_t keep;

    // For a checkpoint source, the image after the last accepted row.
    [[nodiscard]] constexpr std::uint32_t checkpoint_row() const noexcept { return keep - 1U; }
};

[[nodiscard]] constexpr RecurrentCommit plan_recurrent_commit(RollbackMode mode,
                                                             std::uint32_t rows, std::uint32_t keep) {
    if (rows == 0 || keep > rows || (mode != RollbackMode::tape && mode != RollbackMode::replay))
        throw std::invalid_argument("invalid recurrent commit");
    if (keep == 0) return {RecurrentCommitSource::base, keep};
    if (keep == rows) return {RecurrentCommitSource::final, keep};
    return {mode == RollbackMode::tape ? RecurrentCommitSource::checkpoint : RecurrentCommitSource::operands, keep};
}

}  // namespace strix::session
