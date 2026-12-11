#pragma once

#include "xport/tp_gather_hip.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace strix::core {

// HIP launch binding for a staged-only pair. The existing Communicator owns
// copies, validation and the transport. Control may borrow it between gathers.
class StagedTpGatherHip {
public:
    using Link = pair::GatherLink<xport::tp_gather::HipOps, dist::Communicator, pair::NoExchange>;

    StagedTpGatherHip(std::uint32_t rank, std::unique_ptr<dist::Transport> transport, std::size_t capacity)
        : communicator_(dist::Group{rank}, std::move(transport), capacity),
          link_(rank, pair::GatherRoute::staged, &communicator_, nullptr) {}

    [[nodiscard]] Link& link() noexcept { return link_; }
    [[nodiscard]] dist::Transport& transport() noexcept { return communicator_.transport(); }

private:
    dist::Communicator communicator_;
    Link link_;
};

} // namespace strix::core
