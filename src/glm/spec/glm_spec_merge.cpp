#include "glm_spec_merge.hpp"

#include <stdexcept>

namespace strix::glm::spec {

void merge_rank_order(std::span<MergeRow> mine, MergeCtl& ctl, std::span<const MergeRow> peer,
                      const MergeCtl& pc, std::uint32_t rank) {
    if (rank > 1 || mine.size() != peer.size())
        throw std::invalid_argument("merge: rank / row count");
    if (!strix::spec::pair_verify_control_matches(ctl, pc))
        throw std::runtime_error("spec control word mismatch between ranks (cycle / step / kind)");
    const MergeCtl& c0 = rank == 0 ? ctl : pc;
    const MergeCtl& c1 = rank == 0 ? pc : ctl;
    MergeCtl out = c0;
    out.replay_flag = c0.replay_flag | c1.replay_flag;
    strix::spec::merge_pair_verify_normalizer(out, c1.mtp_max, c1.mtp_sum);
    ctl = out;
    for (std::size_t r = 0; r < mine.size(); ++r)
        mine[r] = strix::spec::merge_pair_verify_row(mine[r], peer[r], rank);
}

}  // namespace strix::glm::spec
