#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/pair/row_shard.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::pair {

enum class NormImage { none, fp32, bf16 };

struct TensorCollectives {
    unsigned width;
    // The existing next projection's input image, including its rounding point.
    NormImage norm_image = NormImage::none;
    // The owner epilogue keeps rank order, residual and all row-local arithmetic.
    bool owner_epilogue = false;
    // Independent ready windows keep their arithmetic and state in a packed pass.
    bool packed_decode = false;
};

struct NormWireCost {
    std::uint64_t full_bytes, scatter_bytes, gather_bytes;  // per exchange, per direction
    double full_us, sharded_us;
};

// Serial wire budget. A binder can use measured costs for the actual site
// and account separately for compute, staging and overlap.
[[nodiscard]] inline NormWireCost norm_wire_cost(const TensorCollectives& desc, unsigned rows,
                                                unsigned tiles, const dist::LinkCost& link) {
    if (!desc.width || desc.norm_image == NormImage::none || !link.valid() ||
        (tiles != 1 && tiles != 2) || !shardable_rows(rows / tiles) || rows % tiles != 0)
        throw std::invalid_argument("TP2 norm: invalid wire cost inputs");
    const std::uint64_t elements = std::uint64_t{rows / tiles} * desc.width;
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float))
        throw std::overflow_error("TP2 norm: wire size overflow");
    const std::uint64_t full = elements * sizeof(float);
    const std::uint64_t scatter = full / 2;
    const std::uint64_t gather = desc.norm_image == NormImage::bf16 ? full / 4 : scatter;
    return {full, scatter, gather, tiles * link.exchange_us(full),
            tiles * (link.exchange_us(scatter) + link.exchange_us(gather))};
}

// Run one tile. Buffers are disjoint and owned by the caller. The callback
// runs the incumbent rank-ordered reduce + residual/norm epilogue on whole
// rows and writes the native consumer bits. No conversion takes place on wire.
template<class Native, class Exchange, class OwnerEpilogue>
void exchange_norm_rows(const TensorCollectives& desc, unsigned rank, unsigned rows,
                        std::span<const float> partial, std::span<float> peer_partial,
                        std::span<Native> normalized, Exchange&& exchange, OwnerEpilogue&& epilogue) {
    static_assert(std::is_same_v<Native, float> || std::is_same_v<Native, std::uint16_t>);
    constexpr auto image = std::is_same_v<Native, float> ? NormImage::fp32 : NormImage::bf16;
    const auto own = row_shard_owner(ShardRows<1>{0, rows}, rank);
    const auto peer = row_shard_owner(ShardRows<1>{0, rows}, 1U - rank);
    if (!desc.owner_epilogue || desc.norm_image != image || desc.width == 0 ||
        partial.size() / desc.width != rows || partial.size() % desc.width != 0 ||
        normalized.size() != partial.size() || peer_partial.size() != partial.size() / 2)
        throw std::invalid_argument("TP2 norm: site or buffers do not match");

    const auto count = peer_partial.size();
    exchange(std::as_bytes(partial.subspan(peer.elements(desc.width), count)),
             std::as_writable_bytes(peer_partial));
    const auto local = partial.subspan(own.elements(desc.width), count);
    const std::span<const float> remote = peer_partial;
    const auto native_own = normalized.subspan(own.elements(desc.width), count);
    epilogue(own.first, rank == 0 ? local : remote, rank == 0 ? remote : local, native_own);
    exchange(std::as_bytes(native_own),
             std::as_writable_bytes(normalized.subspan(peer.elements(desc.width), count)));
}

// Let the existing slot-pass planner pack whole ready windows up to the
// native row capacity. With the lever off, the caller's incumbent width is
// used (which can already group several requests).
[[nodiscard]] inline unsigned decode_collective_capacity(const TensorCollectives& desc, bool pack,
                                                          unsigned incumbent, unsigned capacity) {
    if (!incumbent || capacity < incumbent || (pack && !desc.packed_decode))
        throw std::invalid_argument("TP2 decode: packed windows unavailable");
    return pack ? capacity : incumbent;
}

// One same-site FP32 exchange. The producer filled all partial rows first.
// Independent work may overlap the transfer but must preserve both buffers,
// avoid the pair transport and finish before returning to the caller.
template<class OnWire, class Consume>
void exchange_decode_partials(const TensorCollectives& desc, unsigned rank, unsigned rows,
                              std::span<const float> partial, std::span<float> peer_partial,
                              dist::Transport& transport, OnWire&& on_wire, Consume&& consume) {
    if (rank > 1 || !rows || !desc.width || partial.size() / desc.width != rows ||
        partial.size() % desc.width != 0 || peer_partial.size() != partial.size())
        throw std::invalid_argument("TP2 decode: rank or buffers do not match");
    auto call = [&on_wire] { on_wire(); };
    transport.exchange_overlapped(std::as_bytes(partial), std::as_writable_bytes(peer_partial),
                                 [](void* arg) { (*static_cast<decltype(call)*>(arg))(); }, &call);
    const std::span<const float> remote = peer_partial;
    consume(rank == 0 ? partial : remote, rank == 0 ? remote : partial);
}

// A binding that can fuse the all-reduce epilogue may consume both partials
// directly, avoiding a full reduced image between the exchange and RMS. The
// epilogue owns all rounding points, including the native consumer image.
template<class Native, class OnWire, class ReduceResidualRms>
void exchange_reduce_norm(const TensorCollectives& desc, unsigned rank, unsigned rows,
                          std::span<const float> partial, std::span<float> peer_partial,
                          std::span<Native> normalized, dist::Transport& transport,
                          OnWire&& on_wire, ReduceResidualRms&& epilogue) {
    static_assert(std::is_same_v<Native, float> || std::is_same_v<Native, std::uint16_t>);
    constexpr auto image = std::is_same_v<Native, float> ? NormImage::fp32 : NormImage::bf16;
    if (!desc.owner_epilogue || desc.norm_image != image || normalized.size() != partial.size())
        throw std::invalid_argument("TP2 reduce norm: incompatible site or consumer image");
    exchange_decode_partials(desc, rank, rows, partial, peer_partial, transport, on_wire,
        [&](std::span<const float> rank0, std::span<const float> rank1) {
            epilogue(rank0, rank1, normalized);
        });
}

}  // namespace strix::pair
