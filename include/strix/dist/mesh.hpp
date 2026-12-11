#pragma once
// Host collectives over N ranks (model- and vendor-agnostic): ordered all-gather and ordered all-reduce built from
// pairwise symmetric exchanges, one per peer. Used for small host records (device facts, plan hashes, partial sums
// of host reductions). PeerSet uses the same schedule for device buffers.
// - Schedule: every rank exchanges with its peers in ascending rank order. Each rank then walks the pairs that touch it
//   in the global lexicographic order of pairs (min, max), so the globally smallest pending pair is the next exchange of
//   both of its ranks and blocking (rendezvous) exchanges cannot deadlock for any N.
// - Order: all_reduce_ordered folds ((p0 + p1) + p2) + ... in rank order on every rank, so every rank holds the same
//   bits; at N == 2 that is p0 + p1, the pair routes' fold.
// - N == 2: exactly one exchange of the own record with the peer (the pair wire, unchanged).
// Home: shared (host shared). Bound by: deploy facts exchange (strix/deploy/binding.hpp exchange_facts).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/dist/transport.hpp"

namespace strix::dist {
// Symmetric exchange with one peer: sends `out`, receives the peer's record of the same size into `in`.
using PeerExchange = std::function<void(std::uint32_t peer, std::span<const std::byte> out, std::span<std::byte> in)>;

template<class Exchange>
void for_each_peer(std::uint32_t rank, std::uint32_t world, Exchange&& exchange) {
    for (std::uint32_t peer = 0; peer < world; ++peer)
        if (peer != rank) exchange(peer);
}

template<class Add>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline float fold_rank_order(const float* first, std::size_t stride, std::uint32_t world, Add add) {
    float sum = *first;
    for (std::uint32_t rank = 1; rank < world; ++rank) sum = add(sum, first[rank * stride]);
    return sum;
}

// `all` holds world records of mine.size() bytes in rank order; all[rank] receives a copy of `mine`.
inline void all_gather(std::uint32_t rank, std::uint32_t world, std::span<const std::byte> mine, std::span<std::byte> all,
                       const PeerExchange& exchange) {
    if (world == 0U || rank >= world) throw std::invalid_argument("mesh: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    const auto size = mine.size();
    if (all.size() != size * world) throw std::invalid_argument("mesh: gather buffer is not world x record bytes");
    if (size != 0U) std::memcpy(all.data() + size * rank, mine.data(), size);
    for_each_peer(rank, world, [&](std::uint32_t peer) { exchange(peer, mine, all.subspan(size * peer, size)); });
}

// Every rank ends with the same values: the rank-ordered left fold of the world partials.
inline void all_reduce_ordered(std::uint32_t rank, std::uint32_t world, std::span<float> values, const PeerExchange& exchange) {
    std::vector<float> partials(values.size() * world);
    all_gather(rank, world, std::as_bytes(values), std::as_writable_bytes(std::span<float>(partials)), exchange);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = fold_rank_order(partials.data() + i, values.size(), world, std::plus<float>{});
}

// PeerExchange over one Transport per peer (peers[r]: the transport joining this rank to rank r; the own slot is
// ignored). A peer without a transport is refused by name: a topology whose collectives need a relay is not a mesh.
inline PeerExchange mesh_exchange(std::vector<Transport*> peers) {
    return [peers = std::move(peers)](std::uint32_t peer, std::span<const std::byte> out, std::span<std::byte> in) {
        if (peer >= peers.size() || peers[peer] == nullptr)
            throw std::invalid_argument("mesh: no direct link to rank " + std::to_string(peer) + " (collectives need a full mesh)");
        peers[peer]->exchange(out, in);
    };
}
} // namespace strix::dist
