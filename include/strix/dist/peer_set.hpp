#pragma once

#include "strix/dist/communicator.hpp"
#include "strix/dist/mesh.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::dist {

// Each declared link owns its communicator and its own wire sequence. A line or ring can use link()
// for point-to-point traffic. Collectives require a full mesh, like the host mesh exchange.
template<class Link>
class BasicPeerSet {
public:
    BasicPeerSet(std::uint32_t rank, std::uint32_t world, std::vector<std::unique_ptr<Link>> links)
        : rank_(rank), world_(world) {
        if (rank >= world) throw std::invalid_argument("dist peers: rank outside world");
        links_.resize(world);
        for (auto& link : links) {
            if (!link) throw std::invalid_argument("dist peers: empty link");
            const auto& group = link->group();
            if (!group.valid_link() || group.rank != rank || group.world != world)
                throw std::invalid_argument("dist peers: mismatched group");
            auto& slot = links_[group.peer_rank()];
            if (slot) throw std::invalid_argument("dist peers: duplicate link");
            slot = std::move(link);
        }
    }

    [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
    [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
    [[nodiscard]] Link& link(std::uint32_t peer) const {
        if (peer >= world_ || !links_[peer])
            throw std::invalid_argument("dist peers: no direct link to rank " + std::to_string(peer));
        return *links_[peer];
    }

    // slot[rank] contains the local payload. All other slots are filled on stream, in global rank
    // order, with exactly bytes per slot. The caller owns world * stride bytes through stream completion.
    template<class Stream>
    void all_gather(Stream stream, void* slots, std::size_t stride, std::size_t bytes, const Tag& tag) {
        // Check the whole local mesh before issuing traffic. A mismatched shape or link failure
        // is fatal to the collective and must wake the other ranks' pending exchanges.
        try {
            if (bytes > stride || stride > (std::numeric_limits<std::size_t>::max)() / world_ || (bytes && !slots))
                throw std::invalid_argument("dist peers: invalid gather slots");
            for_each_peer(rank_, world_, [&](std::uint32_t peer) {
                if (bytes > link(peer).max_bytes()) throw std::invalid_argument("dist peers: gather exceeds link capacity");
            });
            if (bytes == 0U) return;
            auto* base = static_cast<std::byte*>(slots);
            const void* mine = base + stride * rank_;
            for_each_peer(rank_, world_, [&](std::uint32_t peer) {
                link(peer).exchange(stream, mine, base + stride * peer, bytes, tag);
            });
        } catch (...) {
            cancel_pending("dist peers: gather failed");
            throw;
        }
    }

    void cancel_pending(const std::string& reason) noexcept {
        for (const auto& link : links_)
            if (link) link->cancel_pending(reason);
    }

    // After the collective stream has completed, surface device-side transport errors on every link.
    void check_exchanges() const {
        for (const auto& link : links_)
            if (link) link->check_exchanges();
    }

private:
    std::uint32_t rank_;
    std::uint32_t world_;
    std::vector<std::unique_ptr<Link>> links_;
};

using PeerSet = BasicPeerSet<Communicator>;

} // namespace strix::dist
