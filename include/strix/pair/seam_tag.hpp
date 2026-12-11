#pragma once
// Tags of the seam pieces a pair link routes device to device, one sequence per direction.
//
// A seam piece is matched by (kind, layer, request) at both ends. The direction is the link rank of the SENDER
// (dist::Group::link_rank(): 0 for the lower rank), the same value at both peers, and it is the tag's layer; each
// direction numbers its own pieces. The link-rank-0 -> 1 direction keeps the single-sequence tags of the one-way
// pipe byte for byte; a reverse direction counts from zero without consuming numbers of the forward one, so the
// two directions can interleave in any order without either peer losing the match.
#include "strix/dist/communicator.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace strix::pair {

class SeamTags {
public:
    // link_rank: this endpoint's dist::Group::link_rank() (0 or 1).
    explicit SeamTags(std::uint32_t link_rank) : link_rank_(link_rank) {
        if (link_rank > 1U) throw std::invalid_argument("pair seam tags: link rank must be 0 or 1");
    }
    // The tag of the next piece this endpoint sends (sending) or receives (!sending).
    [[nodiscard]] dist::Tag next(bool sending) {
        const std::uint32_t direction = sending ? link_rank_ : 1U - link_rank_;
        return dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), direction, sequence_[direction]++};
    }
    [[nodiscard]] std::uint64_t count(std::uint32_t direction) const { return sequence_.at(direction); }

private:
    std::uint32_t link_rank_;
    std::array<std::uint64_t, 2> sequence_{};
};

}  // namespace strix::pair
